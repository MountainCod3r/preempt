import 'dart:async';

import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import 'api.dart';
import 'config.dart';
import 'input_bar.dart';
import 'message_widgets.dart';
import 'models.dart';
import 'settings_screen.dart';

class ChatScreen extends StatefulWidget {
  final Settings settings;
  const ChatScreen({super.key, required this.settings});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  late Settings _settings;
  final String _conversation = 'default';

  // Preempt conversation: main (branch 0) + forked branches.
  final List<ChatMessage> _messages = [];
  // vLLM baseline (compare mode only).
  final List<ChatMessage> _vllmMessages = [];
  // branch id -> index into _messages.
  final Map<int, int> _branchIndices = {};

  StreamSubscription<StreamToken>? _preemptSub;
  StreamSubscription<StreamToken>? _vllmSub;

  bool _compare = false;
  bool _preemptGen = false;
  bool _vllmGen = false;

  @override
  void initState() {
    super.initState();
    _settings = widget.settings;
    _pullTemplate();
  }

  Future<void> _pullTemplate() async {
    final t = await fetchChatTemplate(_settings);
    if (t.isNotEmpty && t != _settings.chatTemplate) {
      setState(() {
        _settings = Settings(
          serverUrl: _settings.serverUrl,
          vllmUrl: _settings.vllmUrl,
          model: _settings.model,
          braveApiKey: _settings.braveApiKey,
          chatTemplate: t,
        );
      });
      await _settings.save();
    }
  }

  Future<void> _openSettings() async {
    await Navigator.of(context).push(
      MaterialPageRoute(
        builder: (_) => SettingsScreen(
          settings: _settings,
          onSave: (s) async {
            await s.save();
            if (mounted) setState(() => _settings = s);
          },
        ),
      ),
    );
  }

  bool get _generating => _preemptGen || _vllmGen;

  // -------------------------------------------------------------------------
  // sending
  // -------------------------------------------------------------------------

  Future<void> _send(String text, List<Uint8List> images, bool search) async {
    if (_compare) {
      await _sendCompare(text);
    } else {
      await _sendPreempt(text, images, search);
    }
  }

  Future<void> _sendPreempt(
      String text, List<Uint8List> images, bool search) async {
    var content = text;
    if (search && text.isNotEmpty) {
      if (_settings.braveApiKey.isEmpty) {
        ScaffoldMessenger.of(context).showSnackBar(const SnackBar(
          content: Text('No Brave Search API key set — add it in Settings.'),
        ));
      } else {
        try {
          final results = await braveSearch(text, _settings.braveApiKey);
          if (results.isNotEmpty) {
            final sb = StringBuffer('Web search results for "$text":\n\n');
            for (var i = 0; i < results.length; i++) {
              final r = results[i];
              sb.writeln('${i + 1}. ${r.title}');
              sb.writeln(r.url);
              sb.writeln(r.description);
              sb.writeln();
            }
            sb.write('User question: $text');
            content = sb.toString();
          }
        } catch (e) {
          if (mounted) {
            ScaffoldMessenger.of(context)
                .showSnackBar(SnackBar(content: Text('$e')));
          }
        }
      }
    }

    setState(() {
      _messages.add(ChatMessage(role: 'user', content: content, images: images));
      _messages.add(ChatMessage(role: 'assistant', streaming: true, branch: 0));
      _branchIndices[0] = _messages.length - 1;
      _preemptGen = true;
    });

    final request = List<ChatMessage>.from(_messages.where((m) => !m.streaming));

    _preemptSub?.cancel();
    _preemptSub = streamPreempt(_settings, _conversation, request).listen(
      (token) => _onPreemptToken(token),
      onDone: () => setState(() => _preemptGen = false),
    );
  }

  void _onPreemptToken(StreamToken token) {
    if (!mounted) return;
    setState(() {
      if (token.branchStart) {
        _messages.add(ChatMessage(
            role: 'assistant', streaming: true, branch: token.branch));
        _branchIndices[token.branch] = _messages.length - 1;
        return;
      }
      final idx = _branchIndices[token.branch];
      if (idx == null || idx >= _messages.length) return;
      final m = _messages[idx];
      _messages[idx] = m.copyWith(
        content: m.content + token.content,
        reasoning: m.reasoning + token.reasoning,
        streaming: !token.done,
      );
      if (token.done) _preemptGen = false;
    });
  }

  Future<void> _sendCompare(String text) async {
    final user = ChatMessage(role: 'user', content: text);
    setState(() {
      _messages.add(user);
      _messages.add(ChatMessage(role: 'assistant', streaming: true, branch: 0));
      _branchIndices[0] = _messages.length - 1;
      _vllmMessages.add(ChatMessage(role: 'user', content: text));
      _vllmMessages.add(ChatMessage(
          role: 'assistant', streaming: true, source: 'vllm'));
      _preemptGen = true;
      _vllmGen = true;
    });

    final request = List<ChatMessage>.from(_messages.where((m) => !m.streaming));
    final vllmRequest =
        List<ChatMessage>.from(_vllmMessages.where((m) => !m.streaming));

    _preemptSub?.cancel();
    _vllmSub?.cancel();
    _preemptSub = streamPreempt(_settings, _conversation, request).listen(
      (token) => _onPreemptToken(token),
      onDone: () => setState(() => _preemptGen = false),
    );
    _vllmSub = streamOpenAi(_settings.vllmUrl, _settings.model, vllmRequest)
        .listen((token) {
      if (!mounted) return;
      setState(() {
        final last = _vllmMessages.last;
        _vllmMessages[_vllmMessages.length - 1] = last.copyWith(
          content: last.content + token.content,
          reasoning: last.reasoning + token.reasoning,
          streaming: !token.done,
        );
        if (token.done) _vllmGen = false;
      });
    });
  }

  void _stop() {
    _preemptSub?.cancel();
    _vllmSub?.cancel();
    setState(() {
      _preemptGen = false;
      _vllmGen = false;
      for (var i = 0; i < _messages.length; i++) {
        if (_messages[i].streaming) {
          _messages[i] = _messages[i].copyWith(streaming: false);
        }
      }
      for (var i = 0; i < _vllmMessages.length; i++) {
        if (_vllmMessages[i].streaming) {
          _vllmMessages[i] = _vllmMessages[i].copyWith(streaming: false);
        }
      }
    });
  }

  void _copy(ChatMessage m) {
    Clipboard.setData(ClipboardData(text: m.content));
    ScaffoldMessenger.of(context).showSnackBar(const SnackBar(
        content: Text('Response copied'), duration: Duration(seconds: 1)));
  }

  // -------------------------------------------------------------------------
  // build
  // -------------------------------------------------------------------------

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('Preempt Chat — ${_settings.model}'),
        actions: [
          IconButton(
            icon: Icon(_compare ? Icons.view_agenda_outlined : Icons.compare),
            tooltip: _compare ? 'Single view' : 'Side-by-side (preempt vs vLLM)',
            onPressed: () => setState(() => _compare = !_compare),
          ),
          IconButton(
            icon: const Icon(Icons.settings),
            tooltip: 'Settings',
            onPressed: _openSettings,
          ),
        ],
      ),
      body: _compare ? _buildCompare() : _buildSingle(),
    );
  }

  Widget _buildSingle() {
    return Column(
      children: [
        Expanded(child: _messageList(_messages, showBranch: true)),
        _inputRow(),
      ],
    );
  }

  Widget _buildCompare() {
    return Column(
      children: [
        Expanded(
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              Expanded(
                child: Column(
                  children: [
                    const _PaneHeader('preempt (this runtime)'),
                    Expanded(child: _messageList(_messages, showBranch: true)),
                  ],
                ),
              ),
              const VerticalDivider(width: 1),
              Expanded(
                child: Column(
                  children: [
                    const _PaneHeader('vLLM (baseline)'),
                    Expanded(child: _messageList(_vllmMessages)),
                  ],
                ),
              ),
            ],
          ),
        ),
        _inputRow(),
      ],
    );
  }

  Widget _inputRow() {
    return Row(
      children: [
        Expanded(
          child: InputBar(onSend: _send, busy: false),
        ),
        if (_generating)
          Padding(
            padding: const EdgeInsets.only(right: 8),
            child: IconButton(
              icon: const Icon(Icons.stop_circle_outlined),
              tooltip: 'Stop',
              onPressed: _stop,
            ),
          ),
      ],
    );
  }

  Widget _messageList(List<ChatMessage> msgs, {bool showBranch = false}) {
    if (msgs.isEmpty) {
      return const Center(child: Text('Send a message to start.'));
    }
    return ListView.builder(
      reverse: true,
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
      itemCount: msgs.length,
      itemBuilder: (context, i) {
        final m = msgs[msgs.length - 1 - i];
        final label = showBranch && m.role == 'assistant' && m.branch > 0
            ? 'branch ${m.branch}'
            : null;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          mainAxisSize: MainAxisSize.min,
          children: [
            if (label != null)
              Padding(
                padding: const EdgeInsets.only(top: 6),
                child: Text(
                  '⟳ $label',
                  style: TextStyle(
                      fontSize: 11,
                      color: Theme.of(context).colorScheme.primary),
                ),
              ),
            MessageBubble(
              message: m,
              onCopy: m.role == 'assistant' && m.content.isNotEmpty
                  ? () => _copy(m)
                  : null,
            ),
          ],
        );
      },
    );
  }
}

class _PaneHeader extends StatelessWidget {
  final String label;
  const _PaneHeader(this.label);

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(vertical: 6),
      color: Theme.of(context).colorScheme.surfaceContainerHigh,
      child: Text(
        label,
        textAlign: TextAlign.center,
        style: TextStyle(
          fontSize: 12,
          fontWeight: FontWeight.w600,
          color: Theme.of(context).colorScheme.onSurfaceVariant,
        ),
      ),
    );
  }
}
