import 'package:flutter/material.dart';

import 'config.dart';

/// Settings: server URL, model, Brave Search API key, and the chat template
/// pulled from the server.
class SettingsScreen extends StatefulWidget {
  final Settings settings;
  final Future<void> Function(Settings) onSave;

  const SettingsScreen({super.key, required this.settings, required this.onSave});

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late final TextEditingController _server;
  late final TextEditingController _model;
  late final TextEditingController _brave;

  @override
  void initState() {
    super.initState();
    _server = TextEditingController(text: widget.settings.serverUrl);
    _model = TextEditingController(text: widget.settings.model);
    _brave = TextEditingController(text: widget.settings.braveApiKey);
  }

  @override
  void dispose() {
    _server.dispose();
    _model.dispose();
    _brave.dispose();
    super.dispose();
  }

  Future<void> _save() async {
    final updated = Settings(
      serverUrl: _server.text.trim(),
      model: _model.text.trim(),
      braveApiKey: _brave.text.trim(),
      chatTemplate: widget.settings.chatTemplate,
    );
    await widget.onSave(updated);
    if (mounted) Navigator.of(context).pop();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Settings')),
      body: ListView(
        padding: const EdgeInsets.all(24),
        children: [
          TextField(
            controller: _server,
            decoration: const InputDecoration(
              labelText: 'Server URL',
              helperText: 'Base URL of the preempt server (includes /v1)',
              border: OutlineInputBorder(),
            ),
          ),
          const SizedBox(height: 16),
          TextField(
            controller: _model,
            decoration: const InputDecoration(
              labelText: 'Model',
              border: OutlineInputBorder(),
            ),
          ),
          const SizedBox(height: 16),
          TextField(
            controller: _brave,
            obscureText: true,
            decoration: const InputDecoration(
              labelText: 'Brave Search API key',
              helperText: 'Used by the web-search tool (leave empty to disable)',
              border: OutlineInputBorder(),
            ),
          ),
          const SizedBox(height: 24),
          if (widget.settings.chatTemplate.isNotEmpty) ...[
            Text('Chat template (pulled from server)',
                style: Theme.of(context).textTheme.titleSmall),
            const SizedBox(height: 8),
            Container(
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: Theme.of(context).colorScheme.surfaceContainerLow,
                borderRadius: BorderRadius.circular(10),
              ),
              child: SelectableText(
                widget.settings.chatTemplate,
                style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
              ),
            ),
            const SizedBox(height: 24),
          ],
          FilledButton.icon(
            icon: const Icon(Icons.save),
            label: const Text('Save'),
            onPressed: _save,
          ),
        ],
      ),
    );
  }
}
