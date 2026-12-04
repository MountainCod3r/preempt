import 'dart:convert';
import 'dart:typed_data';

/// A rendered weblink preview (Open Graph metadata).
class LinkPreview {
  final String url;
  final String title;
  final String description;
  final String? imageUrl;
  final String siteName;

  const LinkPreview({
    required this.url,
    required this.title,
    this.description = '',
    this.imageUrl,
    this.siteName = '',
  });
}

/// A Brave Search result.
class SearchResult {
  final String title;
  final String url;
  final String description;

  const SearchResult({
    required this.title,
    required this.url,
    required this.description,
  });
}

/// One streamed token from any backend (preempt or vLLM), normalized to a
/// common shape.
class StreamToken {
  final String content;
  final String reasoning;
  final int branch;
  final bool branchStart;
  final bool done;

  const StreamToken({
    this.content = '',
    this.reasoning = '',
    this.branch = 0,
    this.branchStart = false,
    this.done = false,
  });
}

/// One chat message. `reasoning` holds chain-of-thought (shown greyed out and
/// collapsed), `content` holds the actual answer, `images` holds uploaded
/// images (user messages), and `links` holds weblink previews for URLs found
/// in `content`. `branch` marks a divergent (forked) response.
class ChatMessage {
  final String role; // 'user' | 'assistant' | 'system'
  final String content;
  final String reasoning;
  final List<Uint8List> images;
  final List<LinkPreview> links;
  final bool streaming;
  final int branch; // 0 = main, >0 = forked branch
  final String source; // 'preempt' | 'vllm' (for the compare view)

  const ChatMessage({
    required this.role,
    this.content = '',
    this.reasoning = '',
    this.images = const [],
    this.links = const [],
    this.streaming = false,
    this.branch = 0,
    this.source = '',
  });

  ChatMessage copyWith({
    String? content,
    String? reasoning,
    List<LinkPreview>? links,
    bool? streaming,
    int? branch,
  }) {
    return ChatMessage(
      role: role,
      content: content ?? this.content,
      reasoning: reasoning ?? this.reasoning,
      images: images,
      links: links ?? this.links,
      streaming: streaming ?? this.streaming,
      branch: branch ?? this.branch,
      source: source,
    );
  }

  /// OpenAI request body for this message. User messages with images become a
  /// parts array (`image_url` + `text`); everything else is plain text.
  Map<String, dynamic> toOpenAI() {
    if (role == 'user' && images.isNotEmpty) {
      final parts = <Map<String, dynamic>>[];
      for (final img in images) {
        parts.add({
          'type': 'image_url',
          'image_url': {
            'url': 'data:image/png;base64,${base64Encode(img)}',
          },
        });
      }
      parts.add({'type': 'text', 'text': content});
      return {'role': 'user', 'content': parts};
    }
    return {'role': role, 'content': content};
  }
}
