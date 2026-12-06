# AWAREX phone camera pairing

The phone acts only as a camera. AWAREX receives its video on the laptop, runs the existing driver-safety pipeline there, and displays the annotated stream and analysis on the laptop page. The phone sender caps frames at 640 × 480 and 30 FPS; its JPEG encoding and the local Wi-Fi link add overhead, so actual FPS depends on both devices and the network.

## One-time setup

Phone browsers require a secure HTTPS page for camera access. A local IP address over plain HTTP is not a secure browser context. For a private LAN demo, use a locally trusted development certificate.

1. Reinstall the project extras after this feature's `qrcode` dependency was added:

   ```powershell
   python -m pip install -e ".[all]"
   ```

2. Install [mkcert](https://github.com/FiloSottile/mkcert) on Windows, then open PowerShell and install its local development certificate authority:

   ```powershell
   mkcert -install
   ```

3. Find the laptop's Wi-Fi IPv4 address with `ipconfig` (for example, `192.168.1.25`). From the project root, create a certificate for that exact address:

   ```powershell
   New-Item -ItemType Directory -Force .certs
   mkcert -cert-file .certs\awarex.pem -key-file .certs\awarex-key.pem 192.168.1.25 localhost 127.0.0.1
   ```

   Replace `192.168.1.25` with the laptop's real address. The `.pem` files are ignored by Git. Do not share `rootCA-key.pem`; it can issue certificates trusted by devices that trust your local CA.

4. Copy **only** mkcert's `rootCA.pem` (find its folder with `mkcert -CAROOT`) to the phone and install it as a trusted CA certificate. The exact settings path varies by Android/iOS version. The laptop and phone must be on the same Wi-Fi network, and the phone browser must trust this CA for the QR link's HTTPS certificate to be accepted.

## Each demo session

Start AWAREX from the project root, using the same laptop IP as in the certificate:

```powershell
ai-driver-safety serve --host 0.0.0.0 --port 8000 --ssl-certfile .certs\awarex.pem --ssl-keyfile .certs\awarex-key.pem
```

Open `https://192.168.1.25:8000` on the laptop, replacing the example IP with the real one. In Live Webcam mode, choose **Pair phone camera**, scan its QR code with the phone, and press **Start phone camera** on the phone page. Allow camera access. The phone stream and analysis appear in the laptop's live view. **Stop camera** closes the pairing session.

If Windows asks about firewall access, allow the local app on the private network only. Do not port-forward this development server or expose it to the public internet. The QR link contains a temporary, unguessable session token; create a new pairing after stopping the session.

## Performance and existing mode

The existing laptop webcam URL and capture loop are unchanged. Phone input is a separate WebSocket path that caps camera frames to 640 × 480 and 30 FPS, uses the selected AWAREX profile, and returns the same annotated images, risk updates, events, alert behavior, and session summary shape. JPEG transfer, phone encoding, Wi-Fi quality, and device performance can reduce the received FPS; check the live FPS counter before presenting. Use landscape orientation and a stable local Wi-Fi connection for best results.
