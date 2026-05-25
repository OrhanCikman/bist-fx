import 'dart:convert';
import 'dart:io' show Platform;
import 'package:flutter/foundation.dart' show kIsWeb;
import 'package:http/http.dart' as http;
import '../models/prediction.dart';

class ApiService {
  static String get baseUrl {
    if (kIsWeb) {
      return 'http://localhost:8000';        // Web browser
    }
    if (!kIsWeb && Platform.isAndroid) {
      return 'http://10.0.2.2:8000';        // Android emulator (host loopback)
    }
    return 'http://localhost:8000';          // Windows/macOS desktop
  }

  Future<List<AssetPrediction>> fetchPredictions() async {
    final response = await http.get(Uri.parse('$baseUrl/api/predict'));
    if (response.statusCode == 200) {
      final data = json.decode(response.body);
      final predictions = (data['predictions'] as List)
          .map((p) => AssetPrediction.fromJson(p))
          .toList();
      return predictions;
    }
    throw Exception('Failed to load predictions: ${response.statusCode}');
  }

  Future<List<AssetInfo>> fetchAssets() async {
    final response = await http.get(Uri.parse('$baseUrl/api/assets'));
    if (response.statusCode == 200) {
      final data = json.decode(response.body);
      final assets = (data['assets'] as List)
          .map((a) => AssetInfo.fromJson(a))
          .toList();
      return assets;
    }
    throw Exception('Failed to load assets: ${response.statusCode}');
  }

  Future<List<PricePoint>> fetchHistory(String asset, {int days = 9999}) async {
    final response = await http.get(
      Uri.parse('$baseUrl/api/history/$asset?days=$days'),
    );
    if (response.statusCode == 200) {
      final data = json.decode(response.body);
      final points = (data['data'] as List)
          .map((p) => PricePoint.fromJson(p))
          .toList();
      return points;
    }
    throw Exception('Failed to load history: ${response.statusCode}');
  }

  Future<Map<String, AssetMetrics>> fetchMetrics() async {
    final response = await http.get(Uri.parse('$baseUrl/api/metrics'));
    if (response.statusCode == 200) {
      final data = json.decode(response.body);
      final lstm = data['lstm'] as Map<String, dynamic>? ?? {};
      return lstm.map(
        (key, value) => MapEntry(key, AssetMetrics.fromJson(value)),
      );
    }
    throw Exception('Failed to load metrics: ${response.statusCode}');
  }

  Future<Map<String, Map<String, AssetMetrics>>> fetchAllModelMetrics() async {
    final response = await http.get(Uri.parse('$baseUrl/api/metrics'));
    if (response.statusCode == 200) {
      final data = json.decode(response.body);
      final result = <String, Map<String, AssetMetrics>>{};
      for (final model in ['lstm', 'gru', 'rnn']) {
        final raw = data[model] as Map<String, dynamic>? ?? {};
        result[model] = raw.map((k, v) => MapEntry(k, AssetMetrics.fromJson(v as Map<String, dynamic>)));
      }
      return result;
    }
    throw Exception('Failed to load metrics: ${response.statusCode}');
  }

  Future<Map<String, dynamic>> fetchBaselines() async {
    final response = await http.get(Uri.parse('$baseUrl/api/metrics'));
    if (response.statusCode == 200) {
      final data = json.decode(response.body);
      return data['baselines'] as Map<String, dynamic>? ?? {};
    }
    throw Exception('Failed to load baselines: ${response.statusCode}');
  }

  Future<ForecastData> fetchForecast(String asset,
      {String horizon = '1Y', String model = 'lstm'}) async {
    final response = await http.get(
      Uri.parse('$baseUrl/api/forecast/$asset?horizon=$horizon&model=$model'),
    );
    if (response.statusCode == 200) {
      return ForecastData.fromJson(json.decode(response.body));
    }
    throw Exception('Failed to load forecast: ${response.statusCode}');
  }

  Future<Map<String, dynamic>> fetchSummary() async {
    final response = await http.get(Uri.parse('$baseUrl/api/summary'));
    if (response.statusCode == 200) {
      return json.decode(response.body);
    }
    throw Exception('Failed to load summary: ${response.statusCode}');
  }

  Future<ForecastData?> fetchPredictSeries(String asset) async {
    try {
      final response = await http.get(
          Uri.parse('$baseUrl/api/predict/series/$asset'));
      if (response.statusCode == 200) {
        final json = jsonDecode(response.body);
        // Map to ForecastData (reuse same model — series fields match)
        final series = (json['series'] as List)
            .map((p) => ForecastPoint(
                  date: p['date'] ?? '',
                  actualPrice: (p['actual_price'] ?? 0).toDouble(),
                  predictedPrice: (p['predicted_price'] ?? 0).toDouble(),
                  autoregressivePrice: (p['predicted_price'] ?? 0).toDouble(),
                  actualDir: (p['actual_dir'] ?? 0) as int,
                  predictedDir: (p['predicted_dir'] ?? 0) as int,
                  arPredictedDir: (p['predicted_dir'] ?? 0) as int,
                ))
            .toList();
        return ForecastData(
          asset: json['asset'] ?? asset,
          label: json['label'] ?? asset,
          horizon: 'LIVE',
          nDays: (json['n_days'] ?? series.length) as int,
          mae: (json['mae'] ?? 0).toDouble(),
          rmse: (json['rmse'] ?? 0).toDouble(),
          directionalAccuracy: (json['dir_acc'] ?? 0).toDouble(),
          series: series,
        );
      }
    } catch (_) {}
    return null;
  }

  Future<String> refreshData() async {
    try {
      final response =
          await http.post(Uri.parse('$baseUrl/api/refresh'));
      if (response.statusCode == 200) {
        final data = json.decode(response.body);
        return data['last_date'] ?? 'ok';
      }
    } catch (_) {}
    return 'failed';
  }

  Future<List<MultiHorizonPrediction>> fetchMultiHorizonPredictions(
      String model) async {
    final response = await http.get(
      Uri.parse('$baseUrl/api/multihorizon?model=$model'),
    );
    if (response.statusCode == 200) {
      final data = json.decode(response.body);
      return (data['predictions'] as List)
          .map((p) => MultiHorizonPrediction.fromJson(p))
          .toList();
    }
    throw Exception('Failed to load multi-horizon predictions: ${response.statusCode}');
  }

  Future<MultiHorizonSeries> fetchMultiHorizonSeries(
      String asset, String model) async {
    final response = await http.get(
      Uri.parse('$baseUrl/api/multihorizon/$asset?model=$model'),
    );
    if (response.statusCode == 200) {
      return MultiHorizonSeries.fromJson(json.decode(response.body));
    }
    throw Exception('Failed to load multi-horizon series: ${response.statusCode}');
  }

  Future<TestSeries?> fetchTestSeries(String asset, String model) async {
    try {
      final response = await http.get(
        Uri.parse('$baseUrl/api/multihorizon/test/$asset?model=$model'),
      );
      if (response.statusCode == 200) {
        return TestSeries.fromJson(json.decode(response.body));
      }
    } catch (_) {}
    return null;
  }
}
