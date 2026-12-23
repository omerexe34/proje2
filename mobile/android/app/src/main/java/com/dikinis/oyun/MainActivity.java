package com.dikinis.oyun;

import android.os.Bundle;
import android.os.SystemClock;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.WebView;
import androidx.activity.EdgeToEdge;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsControllerCompat;
import com.getcapacitor.BridgeActivity;
import com.getcapacitor.WebViewListener;

public class MainActivity extends BridgeActivity {

    // When the page's own process went away the last time, and how often in a row
    private static long goneAt = 0;
    private static int gone = 0;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        registerPlugin(DikHost.class); // before super.onCreate, which starts the bridge
        super.onCreate(savedInstanceState);
        if (getBridge() == null) {
            return; // a phone without a web view: the page that says so is shown already
        }
        EdgeToEdge.enable(this);
        // a swipe from the edge shows the bars for a moment, over the game, without moving it
        WindowCompat.getInsetsController(getWindow(), getWindow().getDecorView()).setSystemBarsBehavior(WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
        // the game has its own sizes: the phone's large type would push buttons out of the picture
        getBridge().getWebView().getSettings().setTextZoom(100);
        getBridge().addWebViewListener(new WebViewListener() {
            // The page has a process of its own. Android takes it away when memory runs short (mostly while the game is in the background), or it falls over. Without an answer the
            // whole app would be closed with it; so it gets a new page instead, which finds the ride that was written down. Three times within a minute: it cannot be helped
            @Override
            public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
                long now = SystemClock.elapsedRealtime();
                gone = now - goneAt < 60000 ? gone + 1 : 1;
                goneAt = now;
                if (gone > 2 || isFinishing() || isDestroyed()) {
                    return false;
                }
                recreate();
                return true;
            }
        });
    }
}
