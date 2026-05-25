import 'package:flutter/material.dart';
import 'package:provider/provider.dart';
import 'services/api_service.dart';
import 'providers/prediction_provider.dart';
import 'screens/home_screen.dart';

void main() {
  runApp(const BistPredictionApp());
}

class BistPredictionApp extends StatelessWidget {
  const BistPredictionApp({super.key});

  @override
  Widget build(BuildContext context) {
    return ChangeNotifierProvider(
      create: (_) => PredictionProvider(ApiService()),
      child: MaterialApp(
        title: 'BIST Prediction',
        debugShowCheckedModeBanner: false,
        theme: ThemeData(
          useMaterial3: true,
          colorScheme: ColorScheme.fromSeed(
            seedColor: const Color(0xFF1B5E20),
            brightness: Brightness.light,
          ),
          fontFamily: 'Segoe UI',
        ),
        darkTheme: ThemeData(
          useMaterial3: true,
          colorScheme: ColorScheme.fromSeed(
            seedColor: const Color(0xFF66BB6A),
            brightness: Brightness.dark,
          ),
          fontFamily: 'Segoe UI',
        ),
        themeMode: ThemeMode.system,
        home: const HomeScreen(),
      ),
    );
  }
}
