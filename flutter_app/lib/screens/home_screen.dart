import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import '../models/prediction.dart';
import '../providers/prediction_provider.dart';
import '../widgets/section_header.dart';
import 'detail_screen.dart';
import 'metrics_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      context.read<PredictionProvider>().loadAll();
    });
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(
        title: const Text('BIST Prediction'),
        centerTitle: true,
        elevation: 0,
        actions: [
          IconButton(
            icon: const Icon(Icons.bar_chart),
            tooltip: 'Model Metrics',
            onPressed: () => Navigator.push(
              context,
              MaterialPageRoute(builder: (_) => const MetricsScreen()),
            ),
          ),
          IconButton(
            icon: const Icon(Icons.refresh),
            onPressed: () => context.read<PredictionProvider>().loadAll(),
          ),
        ],
      ),
      body: Consumer<PredictionProvider>(
        builder: (context, provider, _) {
          if (provider.isLoading) {
            return const Center(child: CircularProgressIndicator());
          }
          if (provider.error != null) {
            return Center(
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  const Icon(Icons.error_outline, size: 48, color: Colors.red),
                  const SizedBox(height: 16),
                  Text('Connection Error',
                      style: Theme.of(context).textTheme.titleLarge),
                  const SizedBox(height: 8),
                  Text(provider.error!, textAlign: TextAlign.center),
                  const SizedBox(height: 16),
                  ElevatedButton(
                    onPressed: () => provider.loadAll(),
                    child: const Text('Retry'),
                  ),
                ],
              ),
            );
          }

          return RefreshIndicator(
            onRefresh: () => provider.loadAll(),
            child: ListView(
              padding: const EdgeInsets.all(16),
              children: [
                _buildInfoBanner(provider),
                const SizedBox(height: 20),

                const SectionHeader(title: 'Macro Assets', icon: Icons.public),
                const SizedBox(height: 8),
                ...provider.macroMH.map((p) => MultiHorizonCard(
                      prediction: p,
                      onTap: () => _openDetail(p.asset, p.label),
                    )),

                const SizedBox(height: 24),

                const SectionHeader(
                    title: 'BIST Stocks', icon: Icons.trending_up),
                const SizedBox(height: 8),
                ...provider.stockMH.map((p) => MultiHorizonCard(
                      prediction: p,
                      onTap: () => _openDetail(p.asset, p.label),
                    )),
              ],
            ),
          );
        },
      ),
    );
  }

  Widget _buildInfoBanner(PredictionProvider provider) {
    final date = provider.multiHorizon.isNotEmpty
        ? provider.multiHorizon.first.date ?? 'N/A'
        : 'N/A';
    return Container(
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        gradient: LinearGradient(
          colors: [
            Theme.of(context).colorScheme.primaryContainer,
            Theme.of(context).colorScheme.secondaryContainer,
          ],
        ),
        borderRadius: BorderRadius.circular(16),
      ),
      child: Row(
        children: [
          const Icon(Icons.smart_toy, size: 28),
          const SizedBox(width: 12),
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                Text(
                  'BIST-FX Multi-Horizon Forecast',
                  style: Theme.of(context).textTheme.titleSmall?.copyWith(
                        fontWeight: FontWeight.bold,
                      ),
                ),
                const SizedBox(height: 2),
                Text(
                  'Son: $date  •  14 Varlık  •  5g / 1a / 3a / 1y',
                  style: Theme.of(context).textTheme.bodySmall,
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }

  void _openDetail(String asset, String label) {
    Navigator.push(
      context,
      MaterialPageRoute(
        builder: (_) => DetailScreen(asset: asset, label: label),
      ),
    );
  }
}

// ---------------------------------------------------------------------------
// Multi-horizon prediction card
// ---------------------------------------------------------------------------

class MultiHorizonCard extends StatelessWidget {
  final MultiHorizonPrediction prediction;
  final VoidCallback? onTap;

  const MultiHorizonCard(
      {super.key, required this.prediction, this.onTap});

  @override
  Widget build(BuildContext context) {
    final h5 = prediction.h5d;
    final isUp = h5?.isUp ?? true;
    final color = isUp ? Colors.green : Colors.red;

    return Card(
      margin: const EdgeInsets.only(bottom: 8),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(12)),
      color: (isUp ? Colors.green : Colors.red).withOpacity(0.05),
      elevation: 1,
      child: InkWell(
        onTap: onTap,
        borderRadius: BorderRadius.circular(12),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 14, vertical: 10),
          child: Column(
            children: [
              Row(
                children: [
                  Container(
                    width: 38,
                    height: 38,
                    decoration: BoxDecoration(
                      color: color.withOpacity(0.15),
                      borderRadius: BorderRadius.circular(10),
                    ),
                    child: Icon(
                      isUp ? Icons.arrow_upward : Icons.arrow_downward,
                      color: color,
                      size: 22,
                    ),
                  ),
                  const SizedBox(width: 10),
                  Expanded(
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Text(prediction.label,
                            style: Theme.of(context)
                                .textTheme
                                .titleSmall
                                ?.copyWith(fontWeight: FontWeight.bold)),
                        Text(
                          prediction.currentPrice != null
                              ? 'Current: ${prediction.currentPrice!.toStringAsFixed(2)}'
                              : 'N/A',
                          style: Theme.of(context).textTheme.bodySmall,
                        ),
                      ],
                    ),
                  ),
                  Icon(Icons.chevron_right, color: Colors.grey[400]),
                ],
              ),
              const SizedBox(height: 8),
              Row(
                children: kHorizonLabels.map((lbl) {
                  final h = prediction.horizons[lbl];
                  final hUp = h?.isUp ?? true;
                  final hColor = hUp ? Colors.green : Colors.red;
                  final retStr = h?.predictedReturnPct != null
                      ? '${h!.predictedReturnPct! >= 0 ? '+' : ''}${h.predictedReturnPct!.toStringAsFixed(1)}%'
                      : '—';
                  return Expanded(
                    child: Column(
                      children: [
                        Text(lbl,
                            style: const TextStyle(
                                fontSize: 10, color: Colors.grey)),
                        const SizedBox(height: 2),
                        Container(
                          padding: const EdgeInsets.symmetric(
                              horizontal: 4, vertical: 2),
                          decoration: BoxDecoration(
                            color: hColor.withOpacity(0.12),
                            borderRadius: BorderRadius.circular(4),
                          ),
                          child: Text(
                            retStr,
                            textAlign: TextAlign.center,
                            style: TextStyle(
                              fontSize: 11,
                              fontWeight: FontWeight.bold,
                              color: hColor,
                            ),
                          ),
                        ),
                      ],
                    ),
                  );
                }).toList(),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
