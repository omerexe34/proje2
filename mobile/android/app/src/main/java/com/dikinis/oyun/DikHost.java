package com.dikinis.oyun;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.media.AudioAttributes;
import android.media.AudioFocusRequest;
import android.media.AudioManager;
import android.view.Window;
import android.view.WindowManager;
import androidx.core.content.ContextCompat;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;

/**
 * The few things of the phone that the game needs and no ready-made plugin offers. The other side is src/core/platform.js.
 *
 * keepAwake({ on })  the screen stays on during a ride
 * music({ on })      the game plays its own music: other apps fall silent, and calls or alarms make the game stop
 * event "quiet"      { why: "call" | "headphones" }: stand still and be silent
 * event "loud"       the sound belongs to the game again
 */
@CapacitorPlugin(name = "DikHost")
public class DikHost extends Plugin {

    private AudioManager audio;
    private AudioFocusRequest focus;
    private boolean held = false;
    private boolean lost = false;

    // Headphones pulled out: the music must not go on through the loudspeaker
    private final BroadcastReceiver noisy = new BroadcastReceiver() {
        @Override
        public void onReceive(Context context, Intent intent) {
            if (AudioManager.ACTION_AUDIO_BECOMING_NOISY.equals(intent.getAction())) {
                quiet("headphones");
            }
        }
    };

    @Override
    public void load() {
        audio = (AudioManager) getContext().getSystemService(Context.AUDIO_SERVICE);
        AudioAttributes kind = new AudioAttributes.Builder()
            .setUsage(AudioAttributes.USAGE_GAME)
            .setContentType(AudioAttributes.CONTENT_TYPE_MUSIC)
            .build();
        focus = new AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN)
            .setAudioAttributes(kind)
            .setOnAudioFocusChangeListener(this::focusChanged)
            .build();
        ContextCompat.registerReceiver(
            getContext(),
            noisy,
            new IntentFilter(AudioManager.ACTION_AUDIO_BECOMING_NOISY),
            ContextCompat.RECEIVER_NOT_EXPORTED
        );
    }

    @PluginMethod
    public void keepAwake(PluginCall call) {
        boolean on = Boolean.TRUE.equals(call.getBoolean("on", false));
        getActivity().runOnUiThread(() -> {
            Window window = getActivity().getWindow();
            if (on) {
                window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            } else {
                window.clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
            }
            call.resolve();
        });
    }

    // How many pictures per second the screen shall show; 0: as the phone likes. A game that draws 60 on a screen of 90 or 120 would show them unevenly
    @PluginMethod
    public void rate(PluginCall call) {
        float hz = call.getFloat("hz", 0f);
        getActivity().runOnUiThread(() -> {
            Window window = getActivity().getWindow();
            WindowManager.LayoutParams now = window.getAttributes();
            if (now.preferredRefreshRate != hz) {
                now.preferredRefreshRate = hz;
                window.setAttributes(now);
            }
            call.resolve();
        });
    }

    @PluginMethod
    public void music(PluginCall call) {
        boolean on = Boolean.TRUE.equals(call.getBoolean("on", false));
        getActivity().runOnUiThread(() -> {
            if (on) {
                hold();
            } else {
                release();
            }
            call.resolve();
        });
    }

    // Android takes the sound away for good when another app starts to play. Coming back to the game asks for it again.
    @Override
    protected void handleOnResume() {
        super.handleOnResume();
        if (held && lost) {
            hold();
        }
    }

    @Override
    protected void handleOnDestroy() {
        release();
        try {
            getContext().unregisterReceiver(noisy);
        } catch (IllegalArgumentException e) {
            // was never registered
        }
        super.handleOnDestroy();
    }

    private void hold() {
        held = true;
        boolean ours = audio != null && audio.requestAudioFocus(focus) == AudioManager.AUDIOFOCUS_REQUEST_GRANTED;
        if (ours && lost) {
            notifyListeners("loud", new JSObject());
        }
        lost = !ours;
    }

    private void release() {
        held = false;
        lost = false;
        if (audio != null) {
            audio.abandonAudioFocusRequest(focus);
        }
    }

    private void focusChanged(int change) {
        if (change == AudioManager.AUDIOFOCUS_GAIN) {
            lost = false;
            notifyListeners("loud", new JSObject());
        } else if (change == AudioManager.AUDIOFOCUS_LOSS || change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) {
            lost = true;
            quiet("call");
        }
        // AUDIOFOCUS_LOSS_TRANSIENT_CAN_DUCK (a short beep of a message): the system turns the game down by itself
    }

    private void quiet(String why) {
        JSObject data = new JSObject();
        data.put("why", why);
        notifyListeners("quiet", data);
    }
}
