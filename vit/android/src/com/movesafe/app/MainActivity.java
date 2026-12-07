package com.movesafe.app;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.net.Uri;
import android.net.http.SslCertificate;
import android.net.http.SslError;
import android.os.Bundle;
import android.speech.tts.TextToSpeech;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.SslErrorHandler;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Toast;

import org.json.JSONArray;

import java.net.Inet4Address;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.NetworkInterface;
import java.net.Socket;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;

/**
 * MoveSafe for Android.
 *
 * The analysis (MediaPipe pose, the risk experts and the local Qwen coach) runs
 * on the laptop. This app opens the laptop's MoveSafe page full screen and adds
 * what a plain browser tab lacks: the phone camera without extra prompts each
 * time, spoken cues through Android's own text-to-speech, the screen kept on,
 * and finding the laptop on the Wi-Fi automatically.
 *
 * Security: the laptop uses a self-signed certificate. The app accepts it only
 * for private network addresses (10.x, 172.16-31.x, 192.168.x), and pins the
 * certificate it saw the first time for each address (trust on first use). A
 * different certificate later is refused.
 */
public class MainActivity extends Activity {
    static final int PORT = 8777;
    static final String SETUP = "file:///android_asset/setup.html";
    static final int REQ_CAMERA = 1, REQ_FILE = 2;

    WebView web;
    TextToSpeech tts;
    boolean ttsReady;
    SharedPreferences prefs;
    volatile String currentUrl = SETUP;
    PermissionRequest pendingPermission;
    ValueCallback<Uri[]> fileCallback;
    long lastBack;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        prefs = getSharedPreferences("movesafe", MODE_PRIVATE);
        tts = new TextToSpeech(this, status -> {
            ttsReady = status == TextToSpeech.SUCCESS;
            if (ttsReady) tts.setLanguage(Locale.getDefault());
        });

        web = new WebView(this);
        setContentView(web);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setAllowFileAccess(false);
        s.setMixedContentMode(WebSettings.MIXED_CONTENT_COMPATIBILITY_MODE);
        s.setUserAgentString(s.getUserAgentString() + " MoveSafeApp/1.0");
        web.addJavascriptInterface(new Bridge(), "MoveSafeApp");
        web.setWebViewClient(new Client());
        web.setWebChromeClient(new Chrome());
        web.setDownloadListener((url, ua, disposition, mime, length) -> {
            if (mime != null && mime.startsWith("text/html")) {
                web.loadUrl(url);   // the printable report opens inside the app; Back returns
            } else {
                Toast.makeText(this, "Downloads open on the laptop", Toast.LENGTH_SHORT).show();
            }
        });

        String server = prefs.getString("server", null);
        if (state != null) web.restoreState(state);
        else web.loadUrl(server != null ? server : SETUP);
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        web.saveState(out);
    }

    @Override
    protected void onDestroy() {
        if (tts != null) tts.shutdown();
        web.destroy();
        super.onDestroy();
    }

    @Override
    public void onBackPressed() {
        if (web.canGoBack()) {
            web.goBack();
        } else if (!currentUrl.startsWith(SETUP)) {
            web.loadUrl(SETUP);                       // back from MoveSafe -> server screen
        } else if (System.currentTimeMillis() - lastBack < 2000) {
            super.onBackPressed();
        } else {
            lastBack = System.currentTimeMillis();
            Toast.makeText(this, "Press back again to exit", Toast.LENGTH_SHORT).show();
        }
    }

    // ------------------------------------------------------------------ helpers
    static boolean isPrivateHost(String host) {
        if (host == null) return false;
        if (host.equals("localhost") || host.startsWith("127.")) return true;
        if (host.startsWith("10.") || host.startsWith("192.168.")) return true;
        if (host.startsWith("172.")) {
            try {
                int b = Integer.parseInt(host.split("\\.")[1]);
                return b >= 16 && b <= 31;
            } catch (Exception e) {
                return false;
            }
        }
        return false;
    }

    static String fingerprint(SslCertificate cert) {
        try {
            Bundle b = SslCertificate.saveState(cert);
            byte[] der = b.getByteArray("x509-certificate");
            if (der == null) return null;
            byte[] d = MessageDigest.getInstance("SHA-256").digest(der);
            StringBuilder sb = new StringBuilder();
            for (byte x : d) sb.append(String.format("%02x", x));
            return sb.toString();
        } catch (Exception e) {
            return null;
        }
    }

    static String normalise(String input) {
        String s = input.trim();
        if (s.isEmpty()) return null;
        if (!s.startsWith("http://") && !s.startsWith("https://")) s = "https://" + s;
        Uri u = Uri.parse(s);
        if (u.getHost() == null) return null;
        int port = u.getPort() > 0 ? u.getPort() : PORT;
        return u.getScheme() + "://" + u.getHost() + ":" + port + "/";
    }

    void js(String code) {
        runOnUiThread(() -> web.evaluateJavascript(code, null));
    }

    boolean onSetupPage() {
        return currentUrl != null && currentUrl.startsWith(SETUP);
    }

    // ------------------------------------------------------------------ web clients
    class Client extends WebViewClient {
        @Override
        public void onPageStarted(WebView view, String url, Bitmap favicon) {
            currentUrl = url;
        }

        @Override
        public void onReceivedSslError(WebView view, SslErrorHandler handler, SslError error) {
            String host = Uri.parse(error.getUrl()).getHost();
            String fp = fingerprint(error.getCertificate());
            if (!isPrivateHost(host) || fp == null) {
                handler.cancel();
                showSetupError("Refused an insecure connection to " + host + ".");
                return;
            }
            String pinned = prefs.getString("pin_" + host, null);
            if (pinned == null) {
                prefs.edit().putString("pin_" + host, fp).apply();   // trust on first use
                handler.proceed();
            } else if (pinned.equals(fp)) {
                handler.proceed();
            } else {
                handler.cancel();
                showSetupError("The laptop at " + host + " has a new certificate. If you re-created it with "
                        + "start.bat, tap Forget saved laptop and connect again.");
            }
        }

        @Override
        public void onReceivedError(WebView view, WebResourceRequest req, WebResourceError err) {
            if (req.isForMainFrame() && !req.getUrl().toString().startsWith(SETUP)) {
                showSetupError("Could not reach MoveSafe at " + req.getUrl().getHost()
                        + ". Is start.bat running on the laptop, and is the phone on the same Wi-Fi?");
            }
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest req) {
            String host = req.getUrl().getHost();
            String scheme = req.getUrl().getScheme();
            if (("http".equals(scheme) || "https".equals(scheme)) && !isPrivateHost(host)) {
                startActivity(new Intent(Intent.ACTION_VIEW, req.getUrl()));   // external links -> browser
                return true;
            }
            return false;
        }
    }

    void showSetupError(String msg) {
        runOnUiThread(() -> {
            web.loadUrl(SETUP + "#error=" + Uri.encode(msg));
        });
    }

    class Chrome extends WebChromeClient {
        @Override
        public void onPermissionRequest(PermissionRequest request) {
            runOnUiThread(() -> {
                String host = request.getOrigin().getHost();
                if (!isPrivateHost(host)) {
                    request.deny();
                    return;
                }
                if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                    request.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
                } else {
                    pendingPermission = request;
                    requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA);
                }
            });
        }

        @Override
        public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> callback, FileChooserParams params) {
            if (fileCallback != null) fileCallback.onReceiveValue(null);
            fileCallback = callback;
            try {
                startActivityForResult(params.createIntent(), REQ_FILE);
            } catch (Exception e) {
                fileCallback = null;
                return false;
            }
            return true;
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] perms, int[] results) {
        if (code == REQ_CAMERA && pendingPermission != null) {
            if (results.length > 0 && results[0] == PackageManager.PERMISSION_GRANTED) {
                pendingPermission.grant(new String[]{PermissionRequest.RESOURCE_VIDEO_CAPTURE});
            } else {
                pendingPermission.deny();
                Toast.makeText(this, "Camera permission is needed for the live coach", Toast.LENGTH_LONG).show();
            }
            pendingPermission = null;
        }
    }

    @Override
    protected void onActivityResult(int code, int result, Intent data) {
        if (code == REQ_FILE && fileCallback != null) {
            fileCallback.onReceiveValue(WebChromeClient.FileChooserParams.parseResult(result, data));
            fileCallback = null;
        }
        super.onActivityResult(code, result, data);
    }

    // ------------------------------------------------------------------ JavaScript bridge
    class Bridge {
        /** Spoken coaching cues (Android WebView has no speechSynthesis). Allowed for every page. */
        @JavascriptInterface
        public void speak(String text) {
            if (ttsReady && text != null && text.length() < 200) {
                tts.speak(text, TextToSpeech.QUEUE_FLUSH, null, "cue");
            }
        }

        @JavascriptInterface
        public String saved() {
            if (!onSetupPage()) return "";
            String s = prefs.getString("server", "");
            return s == null ? "" : s;
        }

        @JavascriptInterface
        public void connect(String input) {
            if (!onSetupPage()) return;
            String url = normalise(input);
            if (url == null) {
                js("window.onConnectError && onConnectError('Enter the address that start.bat printed, like 192.168.1.20')");
                return;
            }
            prefs.edit().putString("server", url).apply();
            runOnUiThread(() -> web.loadUrl(url));
        }

        @JavascriptInterface
        public void forget() {
            if (!onSetupPage()) return;
            SharedPreferences.Editor e = prefs.edit();
            for (String k : prefs.getAll().keySet()) e.remove(k);
            e.apply();
        }

        /** Look for MoveSafe (port 8777) on this phone's Wi-Fi subnet; results go to window.onScanResult. */
        @JavascriptInterface
        public void scan() {
            if (!onSetupPage()) return;
            new Thread(() -> {
                List<String> found = Collections.synchronizedList(new ArrayList<>());
                String base = null;
                try {
                    for (NetworkInterface nif : Collections.list(NetworkInterface.getNetworkInterfaces())) {
                        if (!nif.isUp() || nif.isLoopback()) continue;
                        for (InetAddress a : Collections.list(nif.getInetAddresses())) {
                            if (a instanceof Inet4Address && isPrivateHost(a.getHostAddress())) {
                                String ip = a.getHostAddress();
                                base = ip.substring(0, ip.lastIndexOf('.') + 1);
                                if (nif.getName().startsWith("wlan")) break;
                            }
                        }
                        if (base != null && nif.getName().startsWith("wlan")) break;
                    }
                } catch (Exception ignored) {
                }
                if (base == null) {
                    js("onScanResult([], 'Not connected to a Wi-Fi network')");
                    return;
                }
                ExecutorService pool = Executors.newFixedThreadPool(48);
                final String prefix = base;
                for (int i = 1; i < 255; i++) {
                    final String host = prefix + i;
                    pool.execute(() -> {
                        try (Socket sock = new Socket()) {
                            sock.connect(new InetSocketAddress(host, PORT), 400);
                            found.add(host);
                        } catch (Exception ignored) {
                        }
                    });
                }
                pool.shutdown();
                try {
                    pool.awaitTermination(15, TimeUnit.SECONDS);
                } catch (InterruptedException ignored) {
                }
                JSONArray arr = new JSONArray();
                for (String h : found) arr.put(h);
                js("onScanResult(" + arr + ", " + org.json.JSONObject.quote(prefix + "x") + ")");
            }).start();
        }
    }
}
