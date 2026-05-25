# BIST Prediction Flutter App

Mobile application for multi-asset financial prediction using LSTM.

## Prerequisites

- Flutter SDK >= 3.2.0
- Android Studio (for Android emulator)
- Backend API running (FastAPI)

## Setup

1. **Install Flutter SDK:**
   - Download from https://docs.flutter.dev/get-started/install/windows
   - Add to PATH: `C:\flutter\bin`

2. **Install dependencies:**
   ```bash
   cd flutter_app
   flutter pub get
   ```

3. **Start Backend API:**
   ```bash
   cd ..  # project root
   python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```

4. **Configure API URL:**
   - Emulator: `http://10.0.2.2:8000` (default)
   - Physical device: Change `baseUrl` in `lib/services/api_service.dart` to your PC's IP

5. **Run the app:**
   ```bash
   flutter run
   ```

## Architecture

```
flutter_app/
├── lib/
│   ├── main.dart              # App entry point + theme
│   ├── models/
│   │   └── prediction.dart    # Data models
│   ├── services/
│   │   └── api_service.dart   # HTTP API client
│   ├── providers/
│   │   └── prediction_provider.dart  # State management
│   ├── screens/
│   │   ├── home_screen.dart   # Main dashboard
│   │   ├── detail_screen.dart # Asset detail + chart
│   │   └── metrics_screen.dart # Model metrics table
│   └── widgets/
│       ├── prediction_card.dart   # Asset card widget
│       └── section_header.dart    # Section title widget
└── pubspec.yaml               # Dependencies
```

## Features

- 14 asset predictions (BIST-100, USD/TRY, EUR/TRY, Gold + 10 stocks)
- Price direction indicators (UP/DOWN)
- Interactive price charts (fl_chart)
- Model performance metrics table
- Pull-to-refresh
- Dark mode support
- Material Design 3
