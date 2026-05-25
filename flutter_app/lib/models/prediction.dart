class AssetPrediction {
  final String asset;
  final String label;
  final String category;
  final double? currentPrice;
  final double? predictedPrice;
  final double predictedReturn;
  final double predictedReturnPct;
  final String direction;
  final double directionConfidence;
  final String? date;

  AssetPrediction({
    required this.asset,
    required this.label,
    this.category = 'stock',
    this.currentPrice,
    this.predictedPrice,
    required this.predictedReturn,
    required this.predictedReturnPct,
    required this.direction,
    required this.directionConfidence,
    this.date,
  });

  factory AssetPrediction.fromJson(Map<String, dynamic> json) {
    return AssetPrediction(
      asset: json['asset'] ?? '',
      label: json['label'] ?? '',
      category: json['category'] ?? 'stock',
      currentPrice: json['current_price']?.toDouble(),
      predictedPrice: json['predicted_price']?.toDouble(),
      predictedReturn: (json['predicted_return'] ?? 0).toDouble(),
      predictedReturnPct: (json['predicted_return_pct'] ?? 0).toDouble(),
      direction: json['direction'] ?? 'UP',
      directionConfidence: (json['direction_confidence'] ?? 0.5).toDouble(),
      date: json['date'],
    );
  }

  bool get isUp => direction == 'UP';
}

class AssetInfo {
  final String id;
  final String label;
  final String category;
  final bool hasVolume;

  AssetInfo({
    required this.id,
    required this.label,
    required this.category,
    required this.hasVolume,
  });

  factory AssetInfo.fromJson(Map<String, dynamic> json) {
    return AssetInfo(
      id: json['id'] ?? '',
      label: json['label'] ?? '',
      category: json['category'] ?? 'stock',
      hasVolume: json['has_volume'] ?? false,
    );
  }
}

class PricePoint {
  final String date;
  final double close;
  final double? returnVal;

  PricePoint({required this.date, required this.close, this.returnVal});

  factory PricePoint.fromJson(Map<String, dynamic> json) {
    return PricePoint(
      date: json['date'] ?? '',
      close: (json['close'] ?? 0).toDouble(),
      returnVal: json['return']?.toDouble(),
    );
  }
}

class ForecastPoint {
  final String date;
  final double actualPrice;
  final double predictedPrice;       // Walk-Forward
  final double autoregressivePrice;  // Autoregressive
  final int actualDir;
  final int predictedDir;
  final int arPredictedDir;

  ForecastPoint({
    required this.date,
    required this.actualPrice,
    required this.predictedPrice,
    required this.autoregressivePrice,
    required this.actualDir,
    required this.predictedDir,
    required this.arPredictedDir,
  });

  factory ForecastPoint.fromJson(Map<String, dynamic> json) {
    return ForecastPoint(
      date:                json['date'] ?? '',
      actualPrice:         (json['actual_price'] ?? 0).toDouble(),
      predictedPrice:      (json['predicted_price'] ?? 0).toDouble(),
      autoregressivePrice: (json['autoregressive_price'] ?? json['predicted_price'] ?? 0).toDouble(),
      actualDir:           (json['actual_dir'] ?? 0) as int,
      predictedDir:        (json['predicted_dir'] ?? 0) as int,
      arPredictedDir:      (json['ar_predicted_dir'] ?? json['predicted_dir'] ?? 0) as int,
    );
  }
}

class ForecastData {
  final String asset;
  final String label;
  final String horizon;
  final int nDays;
  final double mae;
  final double rmse;
  final double directionalAccuracy;
  final List<ForecastPoint> series;

  ForecastData({
    required this.asset,
    required this.label,
    required this.horizon,
    required this.nDays,
    required this.mae,
    required this.rmse,
    required this.directionalAccuracy,
    required this.series,
  });

  factory ForecastData.fromJson(Map<String, dynamic> json) {
    final metrics = json['metrics'] as Map<String, dynamic>? ?? {};
    return ForecastData(
      asset:               json['asset'] ?? '',
      label:               json['label'] ?? '',
      horizon:             json['horizon'] ?? '1Y',
      nDays:               json['n_days'] ?? 0,
      mae:                 (metrics['MAE'] ?? 0).toDouble(),
      rmse:                (metrics['RMSE'] ?? 0).toDouble(),
      directionalAccuracy: (metrics['DirectionalAccuracy'] ?? 0).toDouble(),
      series: (json['series'] as List? ?? [])
          .map((p) => ForecastPoint.fromJson(p))
          .toList(),
    );
  }
}

// ---------------------------------------------------------------------------
// Multi-horizon models
// ---------------------------------------------------------------------------

const kHorizonLabels = ['5d', '1m', '3m', '1y'];

class HorizonPrediction {
  final String horizon;
  final double? predictedPrice;
  final double? actualPrice;
  final double? predictedReturnPct;
  final String direction;

  HorizonPrediction({
    required this.horizon,
    this.predictedPrice,
    this.actualPrice,
    this.predictedReturnPct,
    required this.direction,
  });

  bool get isUp => direction == 'UP';

  factory HorizonPrediction.fromJson(String horizon, Map<String, dynamic> json) {
    return HorizonPrediction(
      horizon:             horizon,
      predictedPrice:      json['predicted_price']?.toDouble(),
      actualPrice:         json['actual_price']?.toDouble(),
      predictedReturnPct:  json['predicted_return_pct']?.toDouble(),
      direction:           json['direction'] ?? 'UP',
    );
  }
}

class MultiHorizonPrediction {
  final String asset;
  final String label;
  final String category;
  final double? currentPrice;
  final String? date;
  final Map<String, HorizonPrediction> horizons;
  final String model;

  MultiHorizonPrediction({
    required this.asset,
    required this.label,
    required this.category,
    this.currentPrice,
    this.date,
    required this.horizons,
    required this.model,
  });

  HorizonPrediction? get h5d  => horizons['5d'];
  HorizonPrediction? get h1m  => horizons['1m'];
  HorizonPrediction? get h3m  => horizons['3m'];
  HorizonPrediction? get h1y  => horizons['1y'];
  bool get isMacro => ['xu100', 'usdtry', 'eurtry', 'gold'].contains(asset);

  factory MultiHorizonPrediction.fromJson(Map<String, dynamic> json) {
    final rawH = json['horizons'] as Map<String, dynamic>? ?? {};
    final horizons = <String, HorizonPrediction>{};
    for (final h in kHorizonLabels) {
      if (rawH.containsKey(h)) {
        horizons[h] = HorizonPrediction.fromJson(h, rawH[h]);
      }
    }
    return MultiHorizonPrediction(
      asset:        json['asset']         ?? '',
      label:        json['label']         ?? '',
      category:     json['category']      ?? 'stock',
      currentPrice: json['current_price']?.toDouble(),
      date:         json['date'],
      horizons:     horizons,
      model:        json['model']         ?? 'lstm',
    );
  }
}

class HorizonSeriesPoint {
  final String date;
  final double? currentPrice;
  final int? dirPred;
  final int? dirActual;
  final Map<String, double?> predicted;
  final Map<String, double?> actual;

  HorizonSeriesPoint({
    required this.date,
    this.currentPrice,
    this.dirPred,
    this.dirActual,
    required this.predicted,
    required this.actual,
  });

  factory HorizonSeriesPoint.fromJson(Map<String, dynamic> json) {
    final pred   = <String, double?>{};
    final actual = <String, double?>{};
    for (final h in kHorizonLabels) {
      pred[h]   = json['pred_$h']?.toDouble();
      actual[h] = json['actual_$h']?.toDouble();
    }
    return HorizonSeriesPoint(
      date:         json['date']          ?? '',
      currentPrice: json['current_price']?.toDouble(),
      dirPred:      json['dir_pred']   as int?,
      dirActual:    json['dir_actual'] as int?,
      predicted:    pred,
      actual:       actual,
    );
  }
}

class MultiHorizonSeries {
  final String asset;
  final String label;
  final String model;
  final List<String> horizons;
  final List<HorizonSeriesPoint> series;

  MultiHorizonSeries({
    required this.asset,
    required this.label,
    required this.model,
    required this.horizons,
    required this.series,
  });

  factory MultiHorizonSeries.fromJson(Map<String, dynamic> json) {
    return MultiHorizonSeries(
      asset:    json['asset']    ?? '',
      label:    json['label']    ?? '',
      model:    json['model']    ?? 'lstm',
      horizons: List<String>.from(json['horizons'] ?? kHorizonLabels),
      series:   (json['series'] as List? ?? [])
                    .map((p) => HorizonSeriesPoint.fromJson(p))
                    .toList(),
    );
  }
}

// ---------------------------------------------------------------------------
// Test-series models (per-day multi-horizon predictions for historical period)
// ---------------------------------------------------------------------------

class TestSeriesPoint {
  final String date;
  final double currentPrice;
  final double dirConf;
  final Map<String, double?> preds;    // '5d','1m','3m','1y'
  final Map<String, double?> actuals;  // '5d','1m','3m','1y'

  const TestSeriesPoint({
    required this.date,
    required this.currentPrice,
    required this.dirConf,
    required this.preds,
    required this.actuals,
  });

  factory TestSeriesPoint.fromJson(Map<String, dynamic> j) {
    const hs = ['5d', '1m', '3m', '1y'];
    return TestSeriesPoint(
      date:         j['date'] ?? '',
      currentPrice: (j['current_price'] ?? 0).toDouble(),
      dirConf:      (j['direction_conf'] ?? 0.5).toDouble(),
      preds:   {for (final h in hs) h: j['pred_$h']?.toDouble()},
      actuals: {for (final h in hs) h: j['actual_$h']?.toDouble()},
    );
  }
}

class HorizonMetric {
  final double? mae;
  final double? rmse;
  final double? dirAcc;
  final double? f1;
  final int n;

  const HorizonMetric({this.mae, this.rmse, this.dirAcc, this.f1, required this.n});

  factory HorizonMetric.fromJson(Map<String, dynamic> j) => HorizonMetric(
    mae:    (j['mae'] ?? j['MAE'])?.toDouble(),
    rmse:   (j['rmse'] ?? j['RMSE'])?.toDouble(),
    dirAcc: (j['dir_acc'] ?? j['dirAcc'] ?? j['Accuracy'] ?? j['accuracy'])?.toDouble(),
    f1:     (j['f1'] ?? j['F1'])?.toDouble(),
    n:      (j['n'] ?? 0) as int,
  );
}

class TestSeries {
  final String asset;
  final String model;
  final String label;
  final List<TestSeriesPoint> series;
  final Map<String, HorizonMetric> metrics;  // '5d','1m','3m','1y'
  final AssetMetrics? overallMetrics;

  const TestSeries({
    required this.asset,
    required this.model,
    required this.label,
    required this.series,
    required this.metrics,
    this.overallMetrics,
  });

  factory TestSeries.fromJson(Map<String, dynamic> j) {
    const hs = ['5d', '1m', '3m', '1y'];
    final raw = j['metrics'] as Map<String, dynamic>? ?? {};

    AssetMetrics? overall;
    if (raw.containsKey('direction')) {
      final dir = raw['direction'] as Map<String, dynamic>;
      final h5d = raw['5d'] as Map<String, dynamic>? ?? {};
      overall = AssetMetrics(
        mae: (h5d['mae'] ?? h5d['MAE'] ?? 0).toDouble(),
        rmse: (h5d['rmse'] ?? h5d['RMSE'] ?? 0).toDouble(),
        accuracy: (dir['accuracy'] ?? dir['Accuracy'] ?? 0).toDouble(),
        f1: (dir['f1'] ?? dir['F1'] ?? 0).toDouble(),
      );
    } else if (raw.containsKey('5d')) {
      final h5d = raw['5d'] as Map<String, dynamic>;
      overall = AssetMetrics(
        mae: (h5d['mae'] ?? 0).toDouble(),
        rmse: (h5d['rmse'] ?? 0).toDouble(),
        accuracy: (h5d['dir_acc'] ?? 0).toDouble(),
        f1: 0.0,
      );
    }

    return TestSeries(
      asset:   j['asset'] ?? '',
      model:   j['model'] ?? 'lstm',
      label:   j['label'] ?? '',
      series:  (j['series'] as List? ?? [])
          .map((p) => TestSeriesPoint.fromJson(p as Map<String, dynamic>))
          .toList(),
      metrics: {
        for (final h in hs)
          if (raw.containsKey(h))
            h: HorizonMetric.fromJson(raw[h] as Map<String, dynamic>),
      },
      overallMetrics: overall,
    );
  }
}

// ---------------------------------------------------------------------------
class AssetMetrics {
  final double mae;
  final double rmse;
  final double accuracy;
  final double f1;

  AssetMetrics({
    required this.mae,
    required this.rmse,
    required this.accuracy,
    required this.f1,
  });

  factory AssetMetrics.fromJson(Map<String, dynamic> json) {
    final price = json['price'] ?? {};
    final dir = json['direction'] ?? {};
    return AssetMetrics(
      mae: (price['MAE'] ?? 0).toDouble(),
      rmse: (price['RMSE'] ?? 0).toDouble(),
      accuracy: (dir['Accuracy'] ?? 0).toDouble(),
      f1: (dir['F1'] ?? 0).toDouble(),
    );
  }
}
