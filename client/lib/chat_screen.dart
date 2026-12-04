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
  final List<ChatMessage> _messages = [];
  bool _busy = false;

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

  Future<void> _send(String text, List<Uint8List> images, bool search) async {
    if (_busy) return;

    var content = text;

    // Web search (Brave): prepend the results as context for the model.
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
            ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('$e')));
          }
        }
      }
    }

    setState(() {
      _messages.add(ChatMessage(role: 'user', content: content, images: images));
    });

    // The request includes all history; the streaming assistant is added after.
    final requestMessages = List<ChatMessage>.from(_messages);

    setState(() {
      _messages.add(ChatMessage(role: 'assistant', streaming: true));
      _busy = true;
    });

    final assistantIndex = _messages.length - 1;
    var answer = '';
    var reasoning = '';

    void update() {
      if (!mounted) return;
      setState(() {
        _messages[assistantIndex] = _messages[assistantIndex].copyWith(
          content: answer,
          reasoning: reasoning,
          streaming: true,
        );
      });
    }

    try {
      await for (final chunk in streamChat(_settings, requestMessages)) {
        if (chunk.done) break;
        if (chunk.content.isNotEmpty) answer += chunk.content;
        if (chunk.reasoning.isNotEmpty) reasoning += chunk.reasoning;
        update();
      }
    } catch (e) {
      answer += '\n\n[error: $e]';
      update();
    }

    // Weblink previews for URLs in the answer.
    final previews = <LinkPreview>[];
    for (final u in extractUrls(answer).take(4)) {
      final p = await fetchLinkPreview(u);
      if (p.title.isNotEmpty) previews.add(p);
    }

    if (!mounted) return;
    setState(() {
      _messages[assistantIndex] = _messages[assistantIndex].copyWith(
        content: answer,
        reasoning: reasoning,
        streaming: false,
        links: previews,
      );
      _busy = false;
    });
  }

  void _copyMessage(ChatMessage m) {
    Clipboard.setData(ClipboardData(text: m.content));
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(content: Text('Response copied'), duration: Duration(seconds: 1)),
    );
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: Text('Preempt Chat — ${_settings.model}'),
        actions: [
          IconButton(
            icon: const Icon(Icons.settings),
            tooltip: 'Settings',
            onPressed: _openSettings,
          ),
        ],
      ),
      body: Column(
        children: [
          Expanded(
            child: _messages.isEmpty
                ? const Center(child: Text('Send a message to start.'))
                : ListView.builder(
                    reverse: true,
                    padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
                    itemCount: _messages.length,
                    itemBuilder: (context, i) {
                      final m = _messages[_messages.length - 1 - i];
                      return MessageBubble(
                        message: m,
                        onCopy: m.role == 'assistant' && m.content.isNotEmpty
                            ? () => _copyMessage(m)
                            : null,
                      );
                    },
                  ),
          ),
          InputBar(onSend: _send, busy: _busy),
        ],
      ),
    );
  }
}
