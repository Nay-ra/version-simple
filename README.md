# Drowsiness Detection - Simple Version

A prototype that monitors a face, eye closure, and sustained open-mouth events using a live camera. It includes a local OpenCV app and a password-protected browser dashboard.

| File | Purpose |
|---|---|
| `detect.py` | Local camera/video detection app |
| `dashboard.py`, `index.html` | FastAPI backend and browser-based live dashboard |
| `Dockerfile` | Container image definition for Azure Container Apps |
| `eye_cnn.onnx` | Pre-trained eye-open/closed model |
| `face_landmarker.task` | MediaPipe face-landmark model |
| `train.py` | Optional CNN training script |
| `test_metrics.json`, `split.json` | Model evaluation results and subject split |

## Run locally

Use Python 3.11. From this folder, create an environment and install the app dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Local camera app

```powershell
.\.venv\Scripts\python.exe detect.py
```

Press `q` to quit or `m` to switch the eye-detection mode: EAR, CNN, or BOTH. To test a video file:

```powershell
.\.venv\Scripts\python.exe detect.py --video some_video.mp4
```

### Browser dashboard

Set a strong local password and a random session-signing secret, then start the server:

```powershell
$env:APP_PASSWORD = Read-Host "Set a strong demo password (16+ characters)"
$env:SESSION_SECRET = & .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
$env:COOKIE_SECURE = "false"
.\.venv\Scripts\python.exe -m uvicorn dashboard:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>, sign in, and allow camera access. Choose EAR, CNN, or BOTH, then use **Calibrate open eyes** while keeping your eyes open for two seconds.

The browser displays the camera locally and sends about three frames per second to the Python server over a WebSocket. The server processes frames in memory and does not record or save them. The demo accepts one active camera stream at a time.

## Where to deploy it

**Recommended target: Azure Container Apps.** In the Azure Portal, search for **Container Apps** and create a Container App from the image built below. The deployed result is a website with an Azure HTTPS address; visitors see the dashboard, not raw GitHub files. GitHub is optional for hosting this app. A private GitHub repository is useful for source backup, but the live app runs on Azure.

Docker packages the app; it does not host it by itself. You do not need Docker Desktop for the build steps below: Azure Container Registry can build the image from this project folder.

### 1. Create an Azure Container Registry

In the [Azure Portal](https://portal.azure.com):

1. Create a **Resource Group** in a region you can use with your student subscription.
2. Search for **Container registries**, select **Create**, and choose that resource group and the same region.
3. Give the registry a globally unique name. Choose a suitable SKU after checking its cost and student-subscription eligibility. A registry may have a charge even while the app is idle.

### 2. Build and push the image

Install the Azure CLI, open PowerShell in this project folder, and sign in. Replace the placeholder values with your own:

```powershell
az login
az account set --subscription "<your subscription name or ID>"
az acr build --registry <your-registry-name> --image drowsy-monitor:1 .
```

`az acr build` sends this folder to Azure Container Registry, builds the `Dockerfile`, and pushes the image to the registry. Keep `.venv`, passwords, and other secrets out of the build context and source control; `.dockerignore` and `.gitignore` exclude common local files.

### 3. Create the website in Azure Container Apps

In the Azure Portal, search for **Container Apps** and select **Create**:

1. Select the same subscription, resource group, and region as the registry. Create a Container Apps environment if you do not already have one.
2. For the image source, choose **Azure Container Registry** and select your registry and `drowsy-monitor:1` image.
3. Enable a managed identity for the app and grant that identity the **AcrPull** role on the registry. Use that identity for image pulls rather than putting registry credentials in source files.
4. Enable external ingress so the site gets a public HTTPS address. Set the target/container port to **8000**.
5. Add the following application settings. Store the first two as Container App **Secrets**, then reference those secrets as environment variables:
   - `APP_PASSWORD`: a strong password of at least 16 characters.
   - `SESSION_SECRET`: a randomly generated value of at least 32 characters. Generate one with `py -c "import secrets; print(secrets.token_urlsafe(32))"` and keep it out of Git.
   - `COOKIE_SECURE`: `true`.
6. Configure a health probe for `/healthz`. For a small demo, start with minimum replicas `0` and maximum replicas `1`; scale-to-zero may make the first visit take longer.
7. Deploy, open the generated HTTPS URL, sign in, allow camera access, and test the eye calibration and yawn counter.

If the image cannot be pulled on the first start, check that the app's managed identity has `AcrPull` access and that the Container App is configured to use that identity for the registry.

### Cost and access notes

- Azure for Students credit may cover eligible Azure usage, but eligibility, credit expiry, and pricing depend on your subscription and region. Check the Portal before creating resources.
- The Container Registry can have an ongoing charge. Container Apps consumption charges depend on use; scale-to-zero and one maximum replica help limit usage but do not guarantee a zero bill.
- Azure budget alerts are notifications, not automatic spending limits. Monitor costs and delete resources when the demo is finished.
- The dashboard password limits casual use of the app; it does not protect your Azure account or fully prevent resource costs. Do not share the password publicly.
- The local app uses HTTP on `127.0.0.1`; the deployed site must use HTTPS and `COOKIE_SECURE=true` for secure session cookies and browser camera access.

## Detection behavior

- **EAR** estimates eye openness from facial landmarks.
- **CNN** classifies cropped eye images with the included ONNX model.
- **BOTH** reports closed eyes only when EAR and CNN both agree.
- Eyes closed for at least 0.5 seconds triggers WARNING; at least 1 second triggers DANGER.
- A yawn is counted when the mouth ratio remains over its configurable threshold for the selected duration (1.5 seconds by default). A new yawn can count after the mouth closes.

The web dashboard shows eye state, EAR, mouth ratio, CNN open-eye probability, and yawns counted. You can adjust the detection mode, eye threshold, mouth threshold, and yawn duration.

## Tests

Install the test-only dependency and run the focused detection and authentication tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-test.txt
.\.venv\Scripts\python.exe -m unittest -v test_detection_logic test_dashboard_security
```

## Optional model training

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
.\.venv\Scripts\python.exe train.py
```

Training downloads the MRL Eye Dataset (about 340 MB) and writes `my_eye_cnn.onnx`; it does not overwrite `eye_cnn.onnx`. For a quick experiment:

```powershell
.\.venv\Scripts\python.exe train.py --cap 150 --epochs 3
```

## Limitations

- The included CNN reports 96.6% accuracy on 6,043 infrared MRL images from five unseen subjects. That does not establish accuracy on ordinary webcam footage; test and tune it with the intended camera.
- The MRL dataset page does not clearly specify a license. Check with the dataset owner or supervisor before redistribution or publication.
- This is a demonstration prototype, not a medical or driving-safety system. An ALERT status does not guarantee that a person is attentive. The system does not assess head pose.
