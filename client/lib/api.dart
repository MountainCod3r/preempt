import 'dart:async';
import 'dart:convert';

import 'package:http/http.dart' as http;

import 'config.dart';
import 'models.dart';

/// Pull the chat template from the preempt server (Gemma by default).
Future<String> fetchChatTemplate(Settings s) async {
  try {
    final uri = Uri.parse('${s.serverUrl}/chat_template');
    final resp = await http.get(uri).timeout(const Duration(seconds: 5));
    if (resp.statusCode != 200) return '';
    final data = jsonDecode(resp.body) as Map<String, dynamic>;
    return data['template'] as String? ?? '';
  } catch (_) {
    return '';
  }
}

/// Stream a preemptible chat completion from the preempt server.
///
/// The server holds a persistent session per `conversation`; a new message
/// interrupts any running generation and the gate decides fold vs branch.
/// Yields [StreamToken]s (content/reasoning deltas, branch announcements, done).
Stream<StreamToken> streamPreempt(
  Settings s,
  String conversation,
  List<ChatMessage> messages,
) async* {
  final uri = Uri.parse('${s.serverUrl}/chat/completions');
  final body = {
    'conversation': conversation,
    'messages': messages.map((m) => m.toOpenAI()).toList(),
    'temperature': 0.0,
  };

  final client = http.Client();
  final request = http.Request('POST', uri)
    ..headers['Content-Type'] = 'application/json'
    ..headers['Authorization'] = 'Bearer sk-local'
    ..body = jsonEncode(body);

  http.StreamedResponse response;
  try {
    response = await client.send(request);
  } catch (e) {
    client.close();
    yield StreamToken(reasoning: 'error: could not reach server ($e)');
    yield const StreamToken(done: true);
    return;
  }
  if (response.statusCode != 200) {
    final err = await response.stream.bytesToString();
    client.close();
    yield StreamToken(reasoning: 'error: ${response.statusCode}: $err');
    yield const StreamToken(done: true);
    return;
  }

  final lines = response.stream
      .transform(utf8.decoder)
      .transform(const LineSplitter());
  await for (final line in lines) {
    if (!line.startsWith('data:')) continue;
    final payload = line.substring(5).trim();
    if (payload.isEmpty) continue;
    try {
      final obj = jsonDecode(payload) as Map<String, dynamic>;
      yield StreamToken(
        branch: (obj['b'] as num?)?.toInt() ?? 0,
        content: (obj['c'] as String?) ?? '',
        reasoning: (obj['r'] as String?) ?? '',
        branchStart: (obj['new'] as bool?) ?? false,
        done: (obj['done'] as bool?) ?? false,
      );
    } catch (_) {
      // ignore malformed frames
    }
  }
  client.close();
}

/// Stream a completion from a standard OpenAI-compatible server (vLLM).
Stream<StreamToken> streamOpenAi(
  String baseUrl,
  String model,
  List<ChatMessage> messages,
) async* {
  final uri = Uri.parse('$baseUrl/chat/completions');
  final body = {
    'model': model,
    'messages': messages.map((m) => m.toOpenAI()).toList(),
    'max_tokens': 1024,
    'temperature': 0.0,
    'stream': true,
  };

  final client = http.Client();
  final request = http.Request('POST', uri)
    ..headers['Content-Type'] = 'application/json'
    ..body = jsonEncode(body);

  http.StreamedResponse response;
  try {
    response = await client.send(request);
  } catch (e) {
    client.close();
    yield StreamToken(content: '[error: could not reach server ($e)]');
    yield const StreamToken(done: true);
    return;
  }
  if (response.statusCode != 200) {
    final err = await response.stream.bytesToString();
    client.close();
    yield StreamToken(content: '[error ${response.statusCode}: $err]');
    yield const StreamToken(done: true);
    return;
  }

  final lines = response.stream
      .transform(utf8.decoder)
      .transform(const LineSplitter());
  await for (final line in lines) {
    if (!line.startsWith('data:')) continue;
    final payload = line.substring(5).trim();
    if (payload.isEmpty || payload == '[DONE]') continue;
    try {
      final obj = jsonDecode(payload) as Map<String, dynamic>;
      final delta = obj['choices']?[0]?['delta'] as Map<String, dynamic>? ?? {};
      final content = delta['content']?.toString() ?? '';
      final reasoning =
          (delta['reasoning_content'] ?? delta['reasoning'])?.toString() ?? '';
      if (content.isNotEmpty || reasoning.isNotEmpty) {
        yield StreamToken(content: content, reasoning: reasoning);
      }
    } catch (_) {
      // ignore
    }
  }
  yield const StreamToken(done: true);
  client.close();
}

/// Query the Brave Search API. Requires a non-empty [apiKey].
Future<List<SearchResult>> braveSearch(String query, String apiKey) async {
  if (apiKey.isEmpty) {
    throw Exception('No Brave Search API key set (add it in Settings).');
  }
  final uri = Uri.parse(
      'https://api.search.brave.com/res/v1/web/search?q=${Uri.encodeComponent(query)}&count=8');
  final resp = await http.get(uri, headers: {
    'Accept': 'application/json',
    'X-Subscription-Token': apiKey,
  }).timeout(const Duration(seconds: 15));

  if (resp.statusCode != 200) {
    throw Exception('Brave search failed (${resp.statusCode}).');
  }
  final data = jsonDecode(resp.body) as Map<String, dynamic>;
  final results = (data['web']?['results'] as List?) ?? const [];
  return results.map<SearchResult>((r) {
    final m = r as Map<String, dynamic>;
    return SearchResult(
      title: (m['title'] ?? '').toString(),
      url: (m['url'] ?? '').toString(),
      description: (m['description'] ?? '').toString(),
    );
  }).toList();
}

/// Extract http(s) URLs from a block of text.
final RegExp _urlRe = RegExp(r'https?://[^\s]+');

List<String> extractUrls(String text) {
  final seen = <String>{};
  final out = <String>[];
  for (final m in _urlRe.allMatches(text)) {
    var u = m.group(0)!;
    while (u.isNotEmpty && '.,;:!?)]}'.contains(u[u.length - 1])) {
      u = u.substring(0, u.length - 1);
    }
    if (seen.add(u)) out.add(u);
  }
  return out;
}

// ---------------------------------------------------------------------------
// weblink (Open Graph) preview
// ---------------------------------------------------------------------------

String? _firstMatch(RegExp re, String html) {
  final m = re.firstMatch(html);
  if (m == null) return null;
  return _decodeEntities(m.group(1) ?? '').trim();
}

String _decodeEntities(String s) {
  return s
      .replaceAll('&amp;', '&')
      .replaceAll('&lt;', '<')
      .replaceAll('&gt;', '>')
      .replaceAll('&quot;', '"')
      .replaceAll('&#39;', "'");
}

final _ogTitle = RegExp(
    r'<meta[^>]+property="og:title"[^>]+content="([^"]*)"',
    caseSensitive: false);
final _ogDesc = RegExp(
    r'<meta[^>]+property="og:description"[^>]+content="([^"]*)"',
    caseSensitive: false);
final _ogImage = RegExp(
    r'<meta[^>]+property="og:image"[^>]+content="([^"]*)"',
    caseSensitive: false);
final _ogSite = RegExp(
    r'<meta[^>]+property="og:site_name"[^>]+content="([^"]*)"',
    caseSensitive: false);
final _titleTag = RegExp(r'<title[^>]*>([^<]*)</title>', caseSensitive: false);

/// Fetch Open Graph metadata for [url] and return a [LinkPreview].
Future<LinkPreview> fetchLinkPreview(String url) async {
  try {
    final resp = await http.get(Uri.parse(url), headers: {
      'User-Agent':
          'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko)',
    }).timeout(const Duration(seconds: 10));
    if (resp.statusCode != 200) {
      return LinkPreview(url: url, title: '');
    }
    final html = resp.body;
    final title = _firstMatch(_ogTitle, html) ?? _firstMatch(_titleTag, html) ?? '';
    return LinkPreview(
      url: url,
      title: title,
      description: _firstMatch(_ogDesc, html) ?? '',
      imageUrl: _firstMatch(_ogImage, html),
      siteName: _firstMatch(_ogSite, html) ?? Uri.parse(url).host,
    );
  } catch (_) {
    return LinkPreview(url: url, title: '');
  }
}
