import 'dart:convert';

import 'package:shared_preferences/shared_preferences.dart';

/// App settings, persisted to disk via [SharedPreferences].
class Settings {
  static const String defaultServerUrl = 'http://10.0.0.145:8200/v1';
  static const String defaultVllmUrl = 'http://10.0.0.145:8001/v1';
  static const String defaultModel = 'gemma-3-4b-it';

  String serverUrl; // the preempt runtime
  String vllmUrl; // the "normal" vLLM baseline
  String model;
  String braveApiKey;
  String chatTemplate; // pulled from the server; empty until fetched

  Settings({
    this.serverUrl = defaultServerUrl,
    this.vllmUrl = defaultVllmUrl,
    this.model = defaultModel,
    this.braveApiKey = '',
    this.chatTemplate = '',
  });

  Map<String, dynamic> toJson() => {
        'serverUrl': serverUrl,
        'vllmUrl': vllmUrl,
        'model': model,
        'braveApiKey': braveApiKey,
        'chatTemplate': chatTemplate,
      };

  factory Settings.fromJson(Map<String, dynamic> j) => Settings(
        serverUrl: j['serverUrl'] as String? ?? defaultServerUrl,
        vllmUrl: j['vllmUrl'] as String? ?? defaultVllmUrl,
        model: j['model'] as String? ?? defaultModel,
        braveApiKey: j['braveApiKey'] as String? ?? '',
        chatTemplate: j['chatTemplate'] as String? ?? '',
      );

  Future<void> save() async {
    final prefs = await SharedPreferences.getInstance();
    await prefs.setString('settings_v2', jsonEncode(toJson()));
  }

  static Future<Settings> load() async {
    final prefs = await SharedPreferences.getInstance();
    final raw = prefs.getString('settings_v2');
    if (raw == null) return Settings();
    try {
      return Settings.fromJson(jsonDecode(raw) as Map<String, dynamic>);
    } catch (_) {
      return Settings();
    }
  }
}
