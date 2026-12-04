import 'package:flutter/material.dart';
import 'package:flutter/services.dart';
import 'package:flutter_markdown/flutter_markdown.dart';
import 'package:markdown/markdown.dart' as md;
import 'package:url_launcher/url_launcher.dart';

import 'models.dart';

// ---------------------------------------------------------------------------
// Thinking (chain-of-thought) — greyed out, collapsed once the answer starts
// ---------------------------------------------------------------------------

class ThinkingWidget extends StatefulWidget {
  final String reasoning;
  final bool answerStarted;

  const ThinkingWidget({
    super.key,
    required this.reasoning,
    required this.answerStarted,
  });

  @override
  State<ThinkingWidget> createState() => _ThinkingWidgetState();
}

class _ThinkingWidgetState extends State<ThinkingWidget> {
  late bool _expanded;

  @override
  void initState() {
    super.initState();
    // Expanded while still thinking, collapsed once the actual reply begins.
    _expanded = !widget.answerStarted;
  }

  @override
  Widget build(BuildContext context) {
    final grey = Theme.of(context).colorScheme.onSurfaceVariant;
    final words = widget.reasoning.split(RegExp(r'\s+')).where((s) => s.isNotEmpty).length;
    return Container(
      margin: const EdgeInsets.only(bottom: 8),
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: Colors.black.withValues(alpha: 0.03),
        borderRadius: BorderRadius.circular(10),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          InkWell(
            onTap: () => setState(() => _expanded = !_expanded),
            child: Row(
              children: [
                Icon(Icons.psychology_outlined, size: 16, color: grey),
                const SizedBox(width: 6),
                Text(
                  'Thought',
                  style: TextStyle(color: grey, fontSize: 12, fontWeight: FontWeight.w600),
                ),
                if (!_expanded) ...[
                  const SizedBox(width: 6),
                  Text('$words words', style: TextStyle(color: grey, fontSize: 12)),
                ],
                const Spacer(),
                Icon(
                  _expanded ? Icons.expand_less : Icons.expand_more,
                  size: 18,
                  color: grey,
                ),
              ],
            ),
          ),
          if (_expanded)
            Padding(
              padding: const EdgeInsets.only(top: 6),
              child: SelectableText(
                widget.reasoning,
                style: TextStyle(color: grey, fontStyle: FontStyle.italic, fontSize: 13),
              ),
            ),
        ],
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Weblink preview
// ---------------------------------------------------------------------------

class LinkPreviewWidget extends StatelessWidget {
  final LinkPreview preview;

  const LinkPreviewWidget({super.key, required this.preview});

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return InkWell(
      onTap: () => launchUrl(Uri.parse(preview.url), mode: LaunchMode.externalApplication),
      child: Container(
        margin: const EdgeInsets.only(top: 8),
        decoration: BoxDecoration(
          border: Border.all(color: scheme.outlineVariant),
          borderRadius: BorderRadius.circular(10),
        ),
        clipBehavior: Clip.antiAlias,
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            if (preview.imageUrl != null)
              SizedBox(
                width: 96,
                height: 96,
                child: Image.network(
                  preview.imageUrl!,
                  fit: BoxFit.cover,
                  errorBuilder: (_, _, _) => const SizedBox.shrink(),
                ),
              ),
            Expanded(
              child: Padding(
                padding: const EdgeInsets.all(10),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    if (preview.siteName.isNotEmpty)
                      Text(
                        preview.siteName,
                        style: TextStyle(fontSize: 11, color: scheme.onSurfaceVariant),
                        maxLines: 1,
                        overflow: TextOverflow.ellipsis,
                      ),
                    if (preview.title.isNotEmpty)
                      Text(
                        preview.title,
                        style: const TextStyle(fontWeight: FontWeight.w600, fontSize: 13),
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                      ),
                    if (preview.description.isNotEmpty)
                      Text(
                        preview.description,
                        style: TextStyle(fontSize: 12, color: scheme.onSurfaceVariant),
                        maxLines: 2,
                        overflow: TextOverflow.ellipsis,
                      ),
                  ],
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Markdown code block with a copy button
// ---------------------------------------------------------------------------

class CodeBlockWidget extends StatelessWidget {
  final String code;
  final String? language;

  const CodeBlockWidget({super.key, required this.code, this.language});

  @override
  Widget build(BuildContext context) {
    return Container(
      margin: const EdgeInsets.symmetric(vertical: 8),
      decoration: BoxDecoration(
        color: const Color(0xFF1E1E1E),
        borderRadius: BorderRadius.circular(8),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        mainAxisSize: MainAxisSize.min,
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(12, 4, 4, 4),
            child: Row(
              children: [
                Text(
                  language ?? 'code',
                  style: const TextStyle(color: Color(0xFF9E9E9E), fontSize: 11),
                ),
                const Spacer(),
                IconButton(
                  icon: const Icon(Icons.copy, size: 16, color: Color(0xFF9E9E9E)),
                  tooltip: 'Copy code',
                  onPressed: () => Clipboard.setData(ClipboardData(text: code)),
                ),
              ],
            ),
          ),
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            padding: const EdgeInsets.fromLTRB(12, 0, 12, 12),
            child: SelectableText(
              code,
              style: const TextStyle(
                fontFamily: 'monospace',
                fontSize: 13,
                color: Color(0xFFE0E0E0),
              ),
            ),
          ),
        ],
      ),
    );
  }
}

class _CodeBlockBuilder extends MarkdownElementBuilder {
  @override
  Widget? visitElementAfter(md.Element element, TextStyle? preferredStyle) {
    String? language;
    for (final child in element.children ?? const <md.Node>[]) {
      if (child is md.Element && child.tag == 'code') {
        final cls = child.attributes['class'] ?? '';
        if (cls.startsWith('language-')) {
          language = cls.substring('language-'.length);
        }
        break;
      }
    }
    return CodeBlockWidget(code: element.textContent, language: language);
  }
}

// ---------------------------------------------------------------------------
// Message bubble (user + assistant)
// ---------------------------------------------------------------------------

class MessageBubble extends StatelessWidget {
  final ChatMessage message;
  final VoidCallback? onCopy;

  const MessageBubble({super.key, required this.message, this.onCopy});

  @override
  Widget build(BuildContext context) {
    if (message.role == 'user') return _UserBubble(message: message);
    return _AssistantBubble(message: message, onCopy: onCopy);
  }
}

class _UserBubble extends StatelessWidget {
  final ChatMessage message;
  const _UserBubble({required this.message});

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Align(
      alignment: Alignment.centerRight,
      child: Container(
        constraints: const BoxConstraints(maxWidth: 560),
        margin: const EdgeInsets.symmetric(vertical: 6),
        padding: const EdgeInsets.all(12),
        decoration: BoxDecoration(
          color: scheme.primaryContainer,
          borderRadius: BorderRadius.circular(14),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          mainAxisSize: MainAxisSize.min,
          children: [
            if (message.images.isNotEmpty)
              Wrap(
                spacing: 6,
                runSpacing: 6,
                children: [
                  for (final img in message.images)
                    ClipRRect(
                      borderRadius: BorderRadius.circular(8),
                      child: Image.memory(img, width: 96, height: 96, fit: BoxFit.cover),
                    ),
                ],
              ),
            if (message.content.isNotEmpty)
              SelectableText(message.content, style: const TextStyle(fontSize: 14)),
          ],
        ),
      ),
    );
  }
}

class _AssistantBubble extends StatelessWidget {
  final ChatMessage message;
  final VoidCallback? onCopy;
  const _AssistantBubble({required this.message, this.onCopy});

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return Container(
      constraints: const BoxConstraints(maxWidth: 720),
      margin: const EdgeInsets.symmetric(vertical: 6),
      padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
      decoration: BoxDecoration(
        color: scheme.surfaceContainerLow,
        borderRadius: BorderRadius.circular(14),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        mainAxisSize: MainAxisSize.min,
        children: [
          if (message.reasoning.isNotEmpty)
            ThinkingWidget(
              reasoning: message.reasoning,
              answerStarted: message.content.isNotEmpty || !message.streaming,
            ),
          if (message.content.isNotEmpty)
            MarkdownBody(
              data: message.content,
              builders: {'pre': _CodeBlockBuilder()},
              styleSheet: MarkdownStyleSheet.fromTheme(Theme.of(context)),
            )
          else if (!message.streaming && message.reasoning.isEmpty)
            Text('(no response)', style: TextStyle(color: scheme.onSurfaceVariant)),
          for (final link in message.links) LinkPreviewWidget(preview: link),
          if (onCopy != null && message.content.isNotEmpty)
            Align(
              alignment: Alignment.centerRight,
              child: TextButton.icon(
                icon: const Icon(Icons.copy, size: 16),
                label: const Text('Copy'),
                onPressed: onCopy,
              ),
            ),
        ],
      ),
    );
  }
}
