import 'package:flutter/material.dart';
import 'package:fl_chart/fl_chart.dart';
import 'package:provider/provider.dart';
import '../models/prediction.dart';
import '../providers/prediction_provider.dart';

// Multi-horizon colours (5d/1m/3m/1y)
const _hColors = {
  '5d': Color(0xFFE53935),
  '1m': Color(0xFFFF6F00),
  '3m': Color(0xFF43A047),
  '1y': Color(0xFF1565C0),
};

class DetailScreen extends StatefulWidget {
  final String asset;
  final String label;

  const DetailScreen({super.key, required this.asset, required this.label});

  @override
  State<DetailScreen> createState() => _DetailScreenState();
}

// Per-asset .pt dosyası olan modeller (perasset_{model}_{asset}.pt).
// GRU 2026-05-24 itibariyle eklendi (data/models/perasset_gru_*.pt).
const _kDeepModels = ['lstm', 'rnn', 'gru', 'prophet', 'arima'];

class _DetailScreenState extends State<DetailScreen> {
  List<PricePoint> _history      = [];
  bool             _histLoading  = true;
  late String      _localModel;
  TestSeries?      _testSeries;
  bool             _testLoading  = false;
  int              _testSelIdx   = -1;

  @override
  void initState() {
    super.initState();
    _localModel = context.read<PredictionProvider>().selectedModel;
    _loadHistory();
    _loadTestSeries();
  }

  Future<void> _loadHistory() async {
    final data = await context.read<PredictionProvider>().getHistory(widget.asset);
    setState(() { _history = data; _histLoading = false; });
  }

  Future<void> _loadTestSeries() async {
    setState(() { _testLoading = true; _testSeries = null; _testSelIdx = -1; });
    final data = await context.read<PredictionProvider>()
        .getTestSeries(widget.asset, model: _localModel);
    setState(() { _testSeries = data; _testLoading = false; });
  }

  @override
  Widget build(BuildContext context) {
    final provider = context.watch<PredictionProvider>();
    final metrics  = _testSeries?.overallMetrics ?? provider.metrics[widget.asset];

    // Current price from last history entry
    final currentPrice = _history.isNotEmpty ? _history.last.close : null;
    final currentDate  = _history.isNotEmpty ? _history.last.date  : '';

    // Multi-horizon predictions for this asset from the selected model
    final mhPred = provider.multiHorizon
        .where((p) => p.asset == widget.asset)
        .toList();
    final mhForModel = mhPred.where((p) => p.model == _localModel).toList();
    final mh = mhForModel.isNotEmpty ? mhForModel.first : null;

    return Scaffold(
      appBar: AppBar(title: Text(widget.label), centerTitle: true),
      body: SingleChildScrollView(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            // ── 1. Current price card ──────────────────────────────
            _buildCurrentPriceCard(currentPrice, currentDate),
            const SizedBox(height: 20),

            // ── 2. Full price history chart (actual only) ────────────
            Text('Tüm Fiyat Geçmişi  (Sadece Gerçek Değerler)',
                style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            SizedBox(
              height: 200,
              child: _histLoading
                  ? const Center(child: CircularProgressIndicator())
                  : _history.isEmpty
                      ? const Center(child: Text('Veri yok'))
                      : _buildHistoryChart(),
            ),
            const SizedBox(height: 20),

            const SizedBox(height: 20),

            // Model chips
            Text('Model Seç',
                style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 6),
            _buildModelChips(),
            const SizedBox(height: 16),

            // Canli Multi-Horizon Tahminler
            Text('Canlı Tahmin  ($currentDate  →  5g / 1a / 3a / 1y)',
                style: Theme.of(context).textTheme.titleMedium),
            const SizedBox(height: 8),
            if (provider.isLoading)
              const Center(child: CircularProgressIndicator())
            else if (mh == null)
              const Text('Model verisi yok.',
                  style: TextStyle(color: Colors.orange))
            else
              _buildMHCard(mh, currentPrice),
            const SizedBox(height: 20),

            // Test Donemi Tahminleri
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Text('Test Dönemi Tahminleri  (${_localModel.toUpperCase()})' ,
                    style: Theme.of(context).textTheme.titleMedium),
                if (_testLoading)
                  const SizedBox(width: 18, height: 18,
                      child: CircularProgressIndicator(strokeWidth: 2))
                else
                  IconButton(
                    icon: const Icon(Icons.refresh, size: 20),
                    onPressed: _loadTestSeries,
                    tooltip: 'Yenile',
                  ),
              ],
            ),
            Text('Grafiğe dokun  →  gün seç  →  5g/1a/3a/1y tahmin vs gerçek',
                style: Theme.of(context).textTheme.bodySmall
                    ?.copyWith(color: Colors.orange)),
            const SizedBox(height: 8),
            if (_testLoading)
              const SizedBox(height: 200,
                  child: Center(child: CircularProgressIndicator()))
            else if (_testSeries == null || _testSeries!.series.isEmpty)
              const SizedBox(height: 60,
                  child: Center(child: Text('Veri yüklenemedi.')))
            else
              _buildTestSeriesChart(_testSeries!),

            if (_testSeries != null && _testSelIdx >= 0 &&
                _testSelIdx < _testSeries!.series.length)
              _buildTestDayCard(_testSeries!.series[_testSelIdx]),

            if (_testSeries != null && _testSeries!.metrics.isNotEmpty)
              _buildTestMetrics(_testSeries!),

            const SizedBox(height: 20),

            // Model metrics
            if (metrics != null) ...[
              Text('Model Performansı',
                  style: Theme.of(context).textTheme.titleMedium),
              const SizedBox(height: 10),
              _buildMetricsGrid(metrics),
              const SizedBox(height: 16),
            ],
          ],
        ),
      ),
    );
  }

  // -----------------------------------------------------------------------
  // TOP chart — full price history, static
  // -----------------------------------------------------------------------

  Widget _buildHistoryChart() {
    final spots = _history.asMap().entries
        .map((e) => FlSpot(e.key.toDouble(), e.value.close))
        .toList();
    final prices = _history.map((p) => p.close).toList();
    final minY   = prices.reduce((a, b) => a < b ? a : b);
    final maxY   = prices.reduce((a, b) => a > b ? a : b);
    final pad    = (maxY - minY) * 0.08;

    return LineChart(
      LineChartData(
        gridData: FlGridData(show: true, drawVerticalLine: false),
        titlesData: FlTitlesData(
          leftTitles: AxisTitles(
              sideTitles: SideTitles(showTitles: true, reservedSize: 60)),
          bottomTitles:
              AxisTitles(sideTitles: SideTitles(showTitles: false)),
          topTitles:
              AxisTitles(sideTitles: SideTitles(showTitles: false)),
          rightTitles:
              AxisTitles(sideTitles: SideTitles(showTitles: false)),
        ),
        borderData: FlBorderData(show: false),
        minY: minY - pad,
        maxY: maxY + pad,
        lineTouchData: LineTouchData(enabled: false),
        lineBarsData: [
          LineChartBarData(
            spots: spots,
            isCurved: true,
            barWidth: 1.5,
            color: Theme.of(context).colorScheme.primary,
            dotData: FlDotData(show: false),
            belowBarData: BarAreaData(
              show: true,
              color: Theme.of(context).colorScheme.primary.withOpacity(0.07),
            ),
          ),
        ],
      ),
    );
  }

  // -----------------------------------------------------------------------
  // Multi-horizon prediction card
  // -----------------------------------------------------------------------

  Widget _buildMHCard(MultiHorizonPrediction mh, double? currentPrice) {
    final horizons = ['5d', '1m', '3m', '1y'];
    return Card(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      elevation: 3,
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(
              '${mh.label}  •  ${mh.model.toUpperCase()}  •  ${mh.date ?? ""}',
              style: Theme.of(context).textTheme.titleSmall
                  ?.copyWith(fontWeight: FontWeight.bold),
            ),
            const Divider(height: 16),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceAround,
              children: horizons.map((h) {
                final hp    = mh.horizons[h];
                final color = _hColors[h] ?? Colors.grey;
                final isUp  = hp?.isUp ?? true;
                final retStr = hp?.predictedReturnPct != null
                    ? '${hp!.predictedReturnPct! >= 0 ? "+" : ""}${hp.predictedReturnPct!.toStringAsFixed(2)}%'
                    : '—';
                final priceStr = hp?.predictedPrice != null
                    ? hp!.predictedPrice!.toStringAsFixed(2)
                    : '—';
                return Column(
                  children: [
                    Text(h, style: TextStyle(fontSize: 11, color: color,
                        fontWeight: FontWeight.bold)),
                    const SizedBox(height: 4),
                    Icon(isUp ? Icons.arrow_upward : Icons.arrow_downward,
                        color: isUp ? Colors.green : Colors.red, size: 16),
                    Text(priceStr,
                        style: const TextStyle(fontSize: 12,
                            fontWeight: FontWeight.bold)),
                    Text(retStr,
                        style: TextStyle(
                            fontSize: 11,
                            color: isUp ? Colors.green : Colors.red)),
                  ],
                );
              }).toList(),
            ),
          ],
        ),
      ),
    );
  }

  // -----------------------------------------------------------------------
  // Model chip selector
  // -----------------------------------------------------------------------

  Widget _buildModelChips() {
    return Wrap(
      spacing: 8,
      children: _kDeepModels.map((m) => ChoiceChip(
        label: Text(kModelLabels[m] ?? m.toUpperCase()),
        selected: m == _localModel,
        selectedColor: Theme.of(context).colorScheme.primaryContainer,
        onSelected: (_) {
          setState(() { _localModel = m; });
          _loadTestSeries();
          context.read<PredictionProvider>().setModel(m);
        },
      )).toList(),
    );
  }


  // -----------------------------------------------------------------------
  // Test-series chart (tappable)
  // -----------------------------------------------------------------------

  Widget _buildTestSeriesChart(TestSeries ts) {
    final pts = ts.series;
    if (pts.isEmpty) return const SizedBox.shrink();

    final prices = pts.map((p) => p.currentPrice).toList();
    final minY = prices.reduce((a, b) => a < b ? a : b) * 0.995;
    final maxY = prices.reduce((a, b) => a > b ? a : b) * 1.005;

    final spots = pts.asMap().entries
        .map((e) => FlSpot(e.key.toDouble(), e.value.currentPrice))
        .toList();

    return SizedBox(
      height: 200,
      child: LineChart(
        LineChartData(
          minY: minY, maxY: maxY,
          gridData: const FlGridData(show: true, drawVerticalLine: false),
          borderData: FlBorderData(show: false),
          titlesData: FlTitlesData(
            leftTitles: const AxisTitles(sideTitles: SideTitles(showTitles: false)),
            rightTitles: const AxisTitles(sideTitles: SideTitles(showTitles: false)),
            topTitles: const AxisTitles(sideTitles: SideTitles(showTitles: false)),
            bottomTitles: AxisTitles(
              sideTitles: SideTitles(
                showTitles: true, interval: (pts.length / 4).ceilToDouble(),
                getTitlesWidget: (v, _) {
                  final i = v.toInt();
                  if (i < 0 || i >= pts.length) return const SizedBox.shrink();
                  final d = pts[i].date;
                  return Text(d.length >= 7 ? d.substring(2, 7) : d,
                      style: const TextStyle(fontSize: 9));
                },
              ),
            ),
          ),
          lineTouchData: LineTouchData(
            touchCallback: (event, response) {
              if (!event.isInterestedForInteractions) return;
              final idx = response?.lineBarSpots?.first.spotIndex ?? -1;
              if (idx >= 0) setState(() => _testSelIdx = idx);
            },
            getTouchedSpotIndicator: (_, spots) => spots.map((s) =>
                TouchedSpotIndicatorData(
                  FlLine(color: Colors.orange, strokeWidth: 1.5,
                      dashArray: [4, 4]),
                  FlDotData(show: true,
                      getDotPainter: (_, __, ___, ____) =>
                          FlDotCirclePainter(radius: 5,
                              color: Colors.orange,
                              strokeColor: Colors.white,
                              strokeWidth: 1.5)),
                )).toList(),
            touchTooltipData: LineTouchTooltipData(
              getTooltipItems: (spots) => spots.map((s) => LineTooltipItem(
                pts[s.spotIndex].date,
                const TextStyle(fontSize: 10, color: Colors.white),
              )).toList(),
            ),
          ),
          lineBarsData: [
            LineChartBarData(
              spots: spots,
              isCurved: true,
              color: Theme.of(context).colorScheme.primary,
              barWidth: 2,
              dotData: FlDotData(
                show: true,
                getDotPainter: (spot, _, __, idx) {
                  final isSelected = idx == _testSelIdx;
                  return FlDotCirclePainter(
                    radius: isSelected ? 6 : 0,
                    color: Colors.orange,
                    strokeColor: Colors.white,
                    strokeWidth: 1.5,
                  );
                },
              ),
            ),
          ],
        ),
      ),
    );
  }

  // -----------------------------------------------------------------------
  // Selected day detail card
  // -----------------------------------------------------------------------

  Widget _buildTestDayCard(TestSeriesPoint pt) {
    const hs = ['5d', '1m', '3m', '1y'];
    final hColors = {'5d': Colors.red, '1m': Colors.orange,
                     '3m': Colors.purple, '1y': Colors.teal};
    return Card(
      margin: const EdgeInsets.only(top: 12),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      elevation: 3,
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                Text(pt.date,
                    style: Theme.of(context).textTheme.titleSmall
                        ?.copyWith(fontWeight: FontWeight.bold)),
                Text('Mevcut: ${pt.currentPrice.toStringAsFixed(2)}',
                    style: Theme.of(context).textTheme.bodySmall),
              ],
            ),
            const Divider(height: 14),
            Row(
              children: [
                const SizedBox(width: 6),
                Expanded(child: Text('Ufuk',
                    style: Theme.of(context).textTheme.bodySmall
                        ?.copyWith(fontWeight: FontWeight.bold))),
                Expanded(child: Text('Tahmin',
                    style: Theme.of(context).textTheme.bodySmall
                        ?.copyWith(fontWeight: FontWeight.bold))),
                Expanded(child: Text('Gercek',
                    style: Theme.of(context).textTheme.bodySmall
                        ?.copyWith(fontWeight: FontWeight.bold))),
                Expanded(child: Text('Hata',
                    style: Theme.of(context).textTheme.bodySmall
                        ?.copyWith(fontWeight: FontWeight.bold))),
                Expanded(child: Text('Yon',
                    style: Theme.of(context).textTheme.bodySmall
                        ?.copyWith(fontWeight: FontWeight.bold))),
              ],
            ),
            const SizedBox(height: 4),
            ...hs.map((h) {
              final pred   = pt.preds[h];
              final actual = pt.actuals[h];
              final color  = hColors[h] ?? Colors.grey;
              final err    = (pred != null && actual != null)
                  ? (pred - actual).abs() : null;
              final dirMatch = (pred != null && actual != null)
                  ? (pred > pt.currentPrice) == (actual > pt.currentPrice) : null;
              return Padding(
                padding: const EdgeInsets.symmetric(vertical: 3),
                child: Row(
                  children: [
                    Container(width: 8, height: 8, margin: const EdgeInsets.only(right: 4),
                        decoration: BoxDecoration(color: color, shape: BoxShape.circle)),
                    Expanded(child: Text(h,
                        style: TextStyle(fontSize: 12, color: color,
                            fontWeight: FontWeight.bold))),
                    Expanded(child: Text(pred?.toStringAsFixed(2) ?? '—',
                        style: const TextStyle(fontSize: 12))),
                    Expanded(child: Text(actual?.toStringAsFixed(2) ?? '—',
                        style: const TextStyle(fontSize: 12))),
                    Expanded(child: Text(err?.toStringAsFixed(2) ?? '—',
                        style: TextStyle(fontSize: 12, color: Colors.orange[700]))),
                    Expanded(child: Icon(
                        dirMatch == null ? Icons.remove
                          : (dirMatch ? Icons.check_circle : Icons.cancel),
                        size: 14,
                        color: dirMatch == null ? Colors.grey
                          : (dirMatch ? Colors.green : Colors.red))),
                  ],
                ),
              );
            }),
          ],
        ),
      ),
    );
  }

  // -----------------------------------------------------------------------
  // Per-horizon metrics
  // -----------------------------------------------------------------------

  Widget _buildTestMetrics(TestSeries ts) {
    const hs = ['5d', '1m', '3m', '1y'];
    final dir5d = ts.metrics['5d']?.dirAcc;
    return Card(
      margin: const EdgeInsets.only(top: 12),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      elevation: 2,
      child: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Test Dönemi Metrikleri  (${ts.model.toUpperCase()}  •  ${ts.series.length} gün)',
                style: Theme.of(context).textTheme.titleSmall
                    ?.copyWith(fontWeight: FontWeight.bold)),
            const SizedBox(height: 4),
            Text('Yön tahmini ufuk bağımsız — modelde tek direction head var.',
                style: Theme.of(context).textTheme.bodySmall
                    ?.copyWith(color: Colors.grey)),
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(child: Text('Ufuk',    style: Theme.of(context).textTheme.bodySmall?.copyWith(fontWeight: FontWeight.bold))),
                Expanded(child: Text('MAE',     style: Theme.of(context).textTheme.bodySmall?.copyWith(fontWeight: FontWeight.bold))),
                Expanded(child: Text('RMSE',    style: Theme.of(context).textTheme.bodySmall?.copyWith(fontWeight: FontWeight.bold))),
                Expanded(child: Text('Yön Acc', style: Theme.of(context).textTheme.bodySmall?.copyWith(fontWeight: FontWeight.bold))),
              ],
            ),
            const Divider(height: 10),
            ...hs.map((h) {
              final m      = ts.metrics[h];
              final is5d   = h == '5d';
              final dirAcc = is5d ? dir5d : null;
              return Padding(
                padding: const EdgeInsets.symmetric(vertical: 4),
                child: Row(
                  children: [
                    Expanded(child: Text(h,
                        style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold,
                            color: _hColors[h]))),
                    Expanded(child: Text(m?.mae?.toStringAsFixed(2) ?? '—',
                        style: const TextStyle(fontSize: 12))),
                    Expanded(child: Text(m?.rmse?.toStringAsFixed(2) ?? '—',
                        style: const TextStyle(fontSize: 12))),
                    Expanded(child: dirAcc != null
                        ? Container(
                            padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 2),
                            decoration: BoxDecoration(
                              color: (dirAcc > 0.5 ? Colors.green : Colors.red).withOpacity(0.12),
                              borderRadius: BorderRadius.circular(6),
                            ),
                            child: Text(
                              '${(dirAcc * 100).toStringAsFixed(1)}%',
                              style: TextStyle(
                                  fontSize: 12, fontWeight: FontWeight.bold,
                                  color: dirAcc > 0.5 ? Colors.green : Colors.red),
                            ),
                          )
                        : const Text('—', style: TextStyle(fontSize: 12, color: Colors.grey))),
                  ],
                ),
              );
            }),
          ],
        ),
      ),
    );
  }

  Widget _buildCurrentPriceCard(double? price, String date) {
    return Card(
      elevation: 3,
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 20, vertical: 14),
        child: Row(
          children: [
            const Icon(Icons.price_check, size: 28, color: Colors.blueGrey),
            const SizedBox(width: 14),
            Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text('Güncel Fiyat  ($date)',
                    style: Theme.of(context).textTheme.bodySmall),
                const SizedBox(height: 4),
                Text(
                  price?.toStringAsFixed(2) ?? 'Yükleniyor...',
                  style: Theme.of(context).textTheme.headlineSmall
                      ?.copyWith(fontWeight: FontWeight.bold),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildMetricsGrid(AssetMetrics metrics) {
    final dirColor  = metrics.accuracy > 0.5 ? Colors.green : Colors.red;
    final f1Color   = metrics.f1 > 0.5 ? Colors.green : Colors.red;
    final horizonRows = _testSeries?.metrics.entries.toList() ?? [];

    return Card(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [

            // ── Fiyat hatası per-horizon tablosu ──────────────────────
            if (horizonRows.isNotEmpty) ...[
              Text('Fiyat Hatası — Ufka Göre',
                  style: Theme.of(context).textTheme.labelMedium
                      ?.copyWith(fontWeight: FontWeight.bold, color: Colors.grey[600])),
              const SizedBox(height: 6),
              Row(
                children: [
                  Expanded(child: Text('Ufuk', style: Theme.of(context).textTheme.bodySmall?.copyWith(fontWeight: FontWeight.bold))),
                  Expanded(child: Text('MAE',  style: Theme.of(context).textTheme.bodySmall?.copyWith(fontWeight: FontWeight.bold))),
                  Expanded(child: Text('RMSE', style: Theme.of(context).textTheme.bodySmall?.copyWith(fontWeight: FontWeight.bold))),
                  Expanded(child: Text('n',    style: Theme.of(context).textTheme.bodySmall?.copyWith(fontWeight: FontWeight.bold))),
                ],
              ),
              const Divider(height: 10),
              ...['5d', '1m', '3m', '1y'].map((h) {
                final m = _testSeries?.metrics[h];
                return Padding(
                  padding: const EdgeInsets.symmetric(vertical: 3),
                  child: Row(
                    children: [
                      Expanded(child: Text(h,
                          style: TextStyle(fontSize: 12, fontWeight: FontWeight.bold,
                              color: _hColors[h] ?? Colors.grey))),
                      Expanded(child: Text(m?.mae?.toStringAsFixed(2) ?? '—',
                          style: const TextStyle(fontSize: 12))),
                      Expanded(child: Text(m?.rmse?.toStringAsFixed(2) ?? '—',
                          style: const TextStyle(fontSize: 12))),
                      Expanded(child: Text(m != null ? '${m.n}' : '—',
                          style: TextStyle(fontSize: 11, color: Colors.grey[500]))),
                    ],
                  ),
                );
              }),
              const SizedBox(height: 14),
            ] else ...[
              Row(
                children: [
                  Expanded(child: _metricTile('MAE (5d)', metrics.mae.toStringAsFixed(2), Icons.straighten)),
                  Expanded(child: _metricTile('RMSE (5d)', metrics.rmse.toStringAsFixed(2), Icons.assessment)),
                ],
              ),
              const SizedBox(height: 14),
            ],

            // ── Yön tahmini özeti ─────────────────────────────────────
            Text('Yön Tahmini (Tüm Test)',
                style: Theme.of(context).textTheme.labelMedium
                    ?.copyWith(fontWeight: FontWeight.bold, color: Colors.grey[600])),
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(
                  child: Container(
                    padding: const EdgeInsets.symmetric(vertical: 10),
                    decoration: BoxDecoration(
                      color: dirColor.withOpacity(0.1),
                      borderRadius: BorderRadius.circular(10),
                      border: Border.all(color: dirColor.withOpacity(0.3)),
                    ),
                    child: Column(
                      children: [
                        Icon(metrics.accuracy > 0.5
                            ? Icons.gps_fixed : Icons.gps_not_fixed,
                            size: 22, color: dirColor),
                        const SizedBox(height: 4),
                        Text('${(metrics.accuracy * 100).toStringAsFixed(1)}%',
                            style: TextStyle(fontSize: 16,
                                fontWeight: FontWeight.bold, color: dirColor)),
                        Text('Accuracy',
                            style: Theme.of(context).textTheme.bodySmall),
                      ],
                    ),
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: Container(
                    padding: const EdgeInsets.symmetric(vertical: 10),
                    decoration: BoxDecoration(
                      color: f1Color.withOpacity(0.1),
                      borderRadius: BorderRadius.circular(10),
                      border: Border.all(color: f1Color.withOpacity(0.3)),
                    ),
                    child: Column(
                      children: [
                        Icon(Icons.score, size: 22, color: f1Color),
                        const SizedBox(height: 4),
                        Text('${(metrics.f1 * 100).toStringAsFixed(1)}%',
                            style: TextStyle(fontSize: 16,
                                fontWeight: FontWeight.bold, color: f1Color)),
                        Text('F1 Score',
                            style: Theme.of(context).textTheme.bodySmall),
                      ],
                    ),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _metricTile(String label, String value, IconData icon) {
    return Row(
      children: [
        Icon(icon, size: 20, color: Theme.of(context).colorScheme.secondary),
        const SizedBox(width: 8),
        Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text(label, style: Theme.of(context).textTheme.bodySmall),
            Text(value, style: Theme.of(context).textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
            )),
          ],
        ),
      ],
    );
  }
}
