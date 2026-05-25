import 'package:flutter/material.dart';
import '../models/prediction.dart';
import '../services/api_service.dart';

const kSupportedModels = ['lstm', 'gru', 'rnn', 'prophet', 'arima'];
// Forecast (1-günlük peşpeşe) modeller — /api/forecast endpoint'i destekler.
const kForecastModels = ['lstm', 'prophet', 'arima'];
const kModelLabels = {
  'lstm':    'LSTM',
  'gru':     'GRU',
  'rnn':     'RNN',
  'sklearn': 'Sklearn',
  'prophet': 'Prophet',
  'arima':   'ARIMA',
};

class PredictionProvider extends ChangeNotifier {
  final ApiService _api;

  PredictionProvider(this._api);

  List<AssetInfo>              _assets      = [];
  Map<String, AssetMetrics>    _metrics     = {};
  Map<String, List<PricePoint>> _historyCache = {};
  Map<String, ForecastData>    _forecastCache = {};
  List<MultiHorizonPrediction> _multiHorizon  = [];
  Map<String, MultiHorizonSeries> _mhSeriesCache = {};
  String _selectedModel = 'lstm';
  bool   _isLoading = false;
  String? _error;

  List<AssetInfo>              get assets        => _assets;
  Map<String, AssetMetrics>    get metrics       => _metrics;
  List<MultiHorizonPrediction> get multiHorizon  => _multiHorizon;
  String                       get selectedModel => _selectedModel;
  bool                         get isLoading     => _isLoading;
  String?                      get error         => _error;

  static const _macroAssets = ['xu100', 'usdtry', 'eurtry', 'gold'];

  List<MultiHorizonPrediction> get macroMH =>
      _multiHorizon.where((p) => _macroAssets.contains(p.asset)).toList();
  List<MultiHorizonPrediction> get stockMH =>
      _multiHorizon.where((p) => !_macroAssets.contains(p.asset)).toList();

  Future<void> setModel(String model) async {
    if (model == _selectedModel) return;
    _selectedModel = model;
    _mhSeriesCache.clear();
    notifyListeners();
    await _loadMultiHorizon();
  }

  Future<void> loadAll() async {
    _isLoading = true;
    _error = null;
    notifyListeners();

    try {
      final results = await Future.wait([
        _api.fetchAssets(),
        _api.fetchMetrics(),
      ]);
      _assets  = results[0] as List<AssetInfo>;
      _metrics = results[1] as Map<String, AssetMetrics>;
    } catch (e) {
      _error = e.toString();
    }

    await _loadMultiHorizon();

    _isLoading = false;
    notifyListeners();
  }

  Future<void> _loadMultiHorizon() async {
    try {
      _multiHorizon = await _api.fetchMultiHorizonPredictions(_selectedModel);
    } catch (_) {
      _multiHorizon = [];
    }
    notifyListeners();
  }

  Future<MultiHorizonSeries?> getMHSeries(String asset, {String? model}) async {
    final m   = model ?? _selectedModel;
    final key = '$asset-$m';
    if (_mhSeriesCache.containsKey(key)) return _mhSeriesCache[key];
    try {
      final data = await _api.fetchMultiHorizonSeries(asset, m);
      _mhSeriesCache[key] = data;
      return data;
    } catch (_) {
      return null;
    }
  }

  Future<ForecastData?> getForecast(String asset, String horizon,
      {String model = 'lstm'}) async {
    final key = '$asset-$horizon-$model';
    if (_forecastCache.containsKey(key)) return _forecastCache[key];
    try {
      final data = await _api.fetchForecast(asset, horizon: horizon, model: model);
      _forecastCache[key] = data;
      return data;
    } catch (_) {
      return null;
    }
  }

  Future<TestSeries?> getTestSeries(String asset, {String? model}) async {
    return _api.fetchTestSeries(asset, model ?? _selectedModel);
  }

  Future<List<PricePoint>> getHistory(String asset) async {
    if (_historyCache.containsKey(asset)) return _historyCache[asset]!;
    try {
      final history = await _api.fetchHistory(asset);
      _historyCache[asset] = history;
      return history;
    } catch (e) {
      return [];
    }
  }
}
