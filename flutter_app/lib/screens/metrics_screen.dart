import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../models/prediction.dart';
import '../providers/prediction_provider.dart';
import '../services/api_service.dart';

const _kBaselineModels = ['Naive', 'MA-5', 'Random Forest', 'Prophet', 'ARIMA(1,0,1)'];
const _kModelColors    = <String, Color>{
  'Naive':          Color(0xFF9E9E9E),
  'MA-5':           Color(0xFF2196F3),
  'Random Forest':  Color(0xFF4CAF50),
  'Prophet':        Color(0xFFFF9800),
  'ARIMA(1,0,1)':   Color(0xFF9C27B0),
  'LSTM':           Color(0xFFE53935),
  'GRU':            Color(0xFF1565C0),
  'RNN':            Color(0xFF43A047),
};
const _kDeepModelColors = <String, Color>{
  'lstm': Color(0xFFE53935),
  'gru':  Color(0xFF1565C0),
  'rnn':  Color(0xFF43A047),
};

class MetricsScreen extends StatefulWidget {
  const MetricsScreen({super.key});

  @override
  State<MetricsScreen> createState() => _MetricsScreenState();
}

class _MetricsScreenState extends State<MetricsScreen> {
  Map<String, Map<String, AssetMetrics>> _allMetrics = {};
  Map<String, dynamic> _baselines      = {};
  bool   _loading       = true;
  String _selectedAsset = 'xu100';
  String _tableModel    = 'lstm';

  @override
  void initState() {
    super.initState();
    _loadAll();
  }

  Future<void> _loadAll() async {
    try {
      final api = ApiService();
      final results = await Future.wait([
        api.fetchAllModelMetrics(),
        api.fetchBaselines(),
      ]);
      setState(() {
        _allMetrics = results[0] as Map<String, Map<String, AssetMetrics>>;
        _baselines  = results[1] as Map<String, dynamic>;
        _loading    = false;
      });
    } catch (_) {
      setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    context.watch<PredictionProvider>();

    return Scaffold(
      appBar: AppBar(title: const Text('Model Metrikleri'), centerTitle: true),
      body: _loading
          ? const Center(child: CircularProgressIndicator())
          : ListView(
              padding: const EdgeInsets.all(16),
              children: [
                _buildHeader(),
                const SizedBox(height: 16),
                _buildModelSelector(),
                const SizedBox(height: 12),
                _buildMetricsTable(),
                const SizedBox(height: 24),
                Text('Model Karşılaştırması — Baseline vs Derin Öğrenme',
                    style: Theme.of(context).textTheme.titleMedium),
                const SizedBox(height: 8),
                _buildAssetSelector(),
                const SizedBox(height: 12),
                _buildComparisonCard(_selectedAsset),
              ],
            ),
    );
  }

  Widget _buildHeader() {
    return Card(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Per-Asset Derin Öğrenme Modelleri',
                style: Theme.of(context).textTheme.titleLarge
                    ?.copyWith(fontWeight: FontWeight.bold)),
            const SizedBox(height: 4),
            Text('14 Varlık  •  LSTM / GRU / RNN  •  4 Ufuk (5g / 1a / 3a / 1y)  •  Her varlık için ayrı model',
                style: Theme.of(context).textTheme.bodySmall),
            const SizedBox(height: 8),
            Wrap(spacing: 6, children: _kDeepModelColors.entries.map((e) => Chip(
              label: Text(e.key.toUpperCase(),
                  style: const TextStyle(fontSize: 11, color: Colors.white)),
              backgroundColor: e.value,
              padding: EdgeInsets.zero,
              materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
            )).toList()),
          ],
        ),
      ),
    );
  }

  Widget _buildModelSelector() {
    return Row(
      children: [
        Text('Model:', style: Theme.of(context).textTheme.titleSmall),
        const SizedBox(width: 10),
        ..._kDeepModelColors.entries.map((e) => Padding(
          padding: const EdgeInsets.only(right: 6),
          child: ChoiceChip(
            label: Text(e.key.toUpperCase()),
            selected: _tableModel == e.key,
            selectedColor: e.value.withOpacity(0.25),
            onSelected: (_) => setState(() => _tableModel = e.key),
          ),
        )),
      ],
    );
  }

  Widget _buildMetricsTable() {
    final metrics = _allMetrics[_tableModel] ?? {};
    final color   = _kDeepModelColors[_tableModel] ?? Colors.red;
    return Card(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
            child: Text('${_tableModel.toUpperCase()}  —  Test Metrikleri  (5g MAE/RMSE)',
                style: Theme.of(context).textTheme.titleSmall
                    ?.copyWith(fontWeight: FontWeight.bold, color: color)),
          ),
          SingleChildScrollView(
            scrollDirection: Axis.horizontal,
            child: DataTable(
              headingRowColor: WidgetStateProperty.all(color.withOpacity(0.1)),
              dataRowMinHeight: 32,
              dataRowMaxHeight: 40,
              columnSpacing: 20,
              columns: const [
                DataColumn(label: Text('Varlık')),
                DataColumn(label: Text('MAE'),     numeric: true),
                DataColumn(label: Text('RMSE'),    numeric: true),
                DataColumn(label: Text('Yön Acc'), numeric: true),
                DataColumn(label: Text('F1'),      numeric: true),
              ],
              rows: metrics.entries.map((entry) {
                final m = entry.value;
                final dirColor = m.accuracy > 0.55 ? Colors.green
                               : m.accuracy < 0.45 ? Colors.red : null;
                return DataRow(cells: [
                  DataCell(Text(_getLabel(entry.key),
                      style: const TextStyle(fontWeight: FontWeight.w600))),
                  DataCell(Text(m.mae.toStringAsFixed(2))),
                  DataCell(Text(m.rmse.toStringAsFixed(2))),
                  DataCell(Text('${(m.accuracy * 100).toStringAsFixed(1)}%',
                      style: TextStyle(color: dirColor,
                          fontWeight: dirColor != null ? FontWeight.bold : null))),
                  DataCell(Text('${(m.f1 * 100).toStringAsFixed(1)}%')),
                ]);
              }).toList(),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildAssetSelector() {
    const assets = [
      'xu100','usdtry','eurtry','gold',
      'thyao','garan','akbnk','eregl',
      'sise','kchol','tuprs','sahol','bimas','asels',
    ];
    return SingleChildScrollView(
      scrollDirection: Axis.horizontal,
      child: Row(
        children: assets.map((a) {
          final sel = a == _selectedAsset;
          return Padding(
            padding: const EdgeInsets.only(right: 6),
            child: ChoiceChip(
              label: Text(_getLabel(a), style: const TextStyle(fontSize: 11)),
              selected: sel,
              onSelected: (_) => setState(() => _selectedAsset = a),
            ),
          );
        }).toList(),
      ),
    );
  }

  Widget _buildComparisonCard(String asset) {
    final assetBaselines = _baselines[asset] as Map<String, dynamic>? ?? {};

    final rows = <_CompRow>[];

    for (final model in _kBaselineModels) {
      final b = assetBaselines[model] as Map<String, dynamic>?;
      if (b != null) {
        rows.add(_CompRow(
          model:    model,
          mae:      (b['MAE']      ?? 0).toDouble(),
          rmse:     (b['RMSE']     ?? 0).toDouble(),
          accuracy: (b['Accuracy'] ?? 0).toDouble(),
          f1:       (b['F1']       ?? 0).toDouble(),
          isDeep:   false,
        ));
      }
    }

    for (final m in ['lstm', 'gru', 'rnn']) {
      final dm = _allMetrics[m]?[asset];
      if (dm != null) {
        rows.add(_CompRow(
          model:    m.toUpperCase(),
          mae:      dm.mae,
          rmse:     dm.rmse,
          accuracy: dm.accuracy,
          f1:       dm.f1,
          isDeep:   true,
        ));
      }
    }

    if (rows.isEmpty) {
      return const Card(
        child: Padding(
          padding: EdgeInsets.all(16),
          child: Text('Veri yok — baseline_models.py çalıştırılmamış olabilir.'),
        ),
      );
    }

    final validMAE = rows.where((r) => r.mae > 0).map((r) => r.mae);
    final minMAE   = validMAE.isNotEmpty
        ? validMAE.reduce((a, b) => a < b ? a : b)
        : -1.0;

    return Card(
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      child: SingleChildScrollView(
        scrollDirection: Axis.horizontal,
        child: DataTable(
          headingRowColor: WidgetStateProperty.all(
              Theme.of(context).colorScheme.secondaryContainer),
          dataRowMinHeight: 32,
          dataRowMaxHeight: 40,
          columnSpacing: 20,
          columns: const [
            DataColumn(label: Text('Model')),
            DataColumn(label: Text('MAE'),     numeric: true),
            DataColumn(label: Text('RMSE'),    numeric: true),
            DataColumn(label: Text('Yön Acc'), numeric: true),
            DataColumn(label: Text('F1'),      numeric: true),
          ],
          rows: rows.map((r) {
            final isBest = r.mae > 0 && r.mae == minMAE;
            final color  = _kModelColors[r.model] ?? Colors.grey;
            final dirColor = r.accuracy > 0.55 ? Colors.green
                           : r.accuracy < 0.45 ? Colors.red : null;
            return DataRow(
              color: WidgetStateProperty.all(
                  isBest ? color.withOpacity(0.10) : null),
              cells: [
                DataCell(Row(children: [
                  Container(
                    width: 10, height: 10,
                    margin: const EdgeInsets.only(right: 6),
                    decoration: BoxDecoration(color: color, shape: BoxShape.circle),
                  ),
                  Text(r.model,
                      style: TextStyle(
                        fontWeight: r.isDeep ? FontWeight.bold : FontWeight.normal,
                      )),
                  if (isBest) ...[
                    const SizedBox(width: 4),
                    const Icon(Icons.star, size: 12, color: Colors.amber),
                  ],
                ])),
                DataCell(Text(r.mae > 0 ? r.mae.toStringAsFixed(2) : '—',
                    style: TextStyle(fontWeight: isBest ? FontWeight.bold : null))),
                DataCell(Text(r.rmse > 0 ? r.rmse.toStringAsFixed(2) : '—')),
                DataCell(Text('${(r.accuracy * 100).toStringAsFixed(1)}%',
                    style: TextStyle(
                      color: dirColor,
                      fontWeight: dirColor != null ? FontWeight.bold : null,
                    ))),
                DataCell(Text('${(r.f1 * 100).toStringAsFixed(1)}%')),
              ],
            );
          }).toList(),
        ),
      ),
    );
  }

  String _getLabel(String asset) {
    const labels = {
      'xu100': 'BIST-100', 'usdtry': 'USD/TRY', 'eurtry': 'EUR/TRY', 'gold': 'Gold',
      'thyao': 'THYAO', 'garan': 'GARAN', 'akbnk': 'AKBNK', 'eregl': 'EREGL',
      'sise': 'SISE', 'kchol': 'KCHOL', 'tuprs': 'TUPRS', 'sahol': 'SAHOL',
      'bimas': 'BIMAS', 'asels': 'ASELS',
    };
    return labels[asset] ?? asset;
  }
}

class _CompRow {
  final String model;
  final double mae, rmse, accuracy, f1;
  final bool   isDeep;
  const _CompRow({
    required this.model, required this.mae, required this.rmse,
    required this.accuracy, required this.f1, this.isDeep = false,
  });
}
