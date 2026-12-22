// Settings of the app shell. Name, id and version live in app.json, the only place where they are changed.
import app from './app.json' with { type: 'json' };

const PINE = '#0f3b32';

/** @type {import('@capacitor/cli').CapacitorConfig} */
export default {
  appId: app.id,
  appName: app.name,
  webDir: 'www',
  backgroundColor: PINE,
  loggingBehavior: 'debug',                                            // release builds write nothing to the system log
  zoomEnabled: false,
  android: {
    minWebViewVersion: 108,                                            // `dvh` in the interface; WebGL 2, workers and class features are older
  },
  ios: {
    contentInset: 'never',                                             // the picture goes to the edges, style.css keeps buttons out of the notch
    scrollEnabled: false,                                              // no rubber band
    allowsLinkPreview: false,
    preferredContentMode: 'mobile',
  },
  server: { errorPath: 'eski.html' },                                  // shown when the phone's WebView is too old for the game
  plugins: {
    SystemBars: { hidden: true, insetsHandling: 'native', initialViewportFitValueHint: 'cover', style: 'DARK', animation: 'NONE' },
    // platform.js hides the splash screen as soon as the game has drawn something; the time limit is only for emergencies
    SplashScreen: { launchAutoHide: true, launchShowDuration: 12000, launchFadeOutDuration: 250, backgroundColor: PINE, showSpinner: false },
  },
};
