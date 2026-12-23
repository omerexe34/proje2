package com.dikinis.oyun;

import android.os.Bundle;
import androidx.activity.EdgeToEdge;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsControllerCompat;
import com.getcapacitor.BridgeActivity;

public class MainActivity extends BridgeActivity {

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        registerPlugin(DikHost.class); // before super.onCreate, which starts the bridge
        super.onCreate(savedInstanceState);
        EdgeToEdge.enable(this);
        // a swipe from the edge shows the bars for a moment, over the game, without moving it
        WindowCompat.getInsetsController(getWindow(), getWindow().getDecorView()).setSystemBarsBehavior(WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
        // the game has its own sizes: the phone's large type would push buttons out of the picture
        getBridge().getWebView().getSettings().setTextZoom(100);
    }
}
