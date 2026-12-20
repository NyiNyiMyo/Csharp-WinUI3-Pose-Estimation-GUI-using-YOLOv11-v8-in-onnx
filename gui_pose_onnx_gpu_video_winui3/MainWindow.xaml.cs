using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.WindowsRuntime;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Microsoft.UI;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;
using Microsoft.UI.Xaml.Controls;
using Microsoft.UI.Xaml.Media.Imaging;
using OpenCvSharp;
using Windows.Storage.Pickers;
using WinRT.Interop;
using Window = Microsoft.UI.Xaml.Window;

namespace gui_pose_onnx_gpu_video_winui3;

// =====================================================================
//  Inference engine (ONNX Runtime, CUDA with CPU fallback)
// =====================================================================
internal sealed class PoseDet
{
    public float X1, Y1, X2, Y2, Conf;
    public float[] Kp = Array.Empty<float>(); // K * 3 (x, y, score) in ORIGINAL image coordinates
}

internal sealed class PoseEngine : IDisposable
{
    private readonly object _lock = new();
    private InferenceSession? _session;
    private string _inputName = "";
    private float[] _input = Array.Empty<float>();

    public int InputW { get; private set; } = 640;
    public int InputH { get; private set; } = 640;
    public string ModelName { get; private set; } = "";
    public string Provider { get; private set; } = "";
    public bool IsLoaded => _session != null;

    public void Load(string path)
    {
        InferenceSession session;
        string provider;
        try
        {
            var opts = new SessionOptions();
            opts.AppendExecutionProvider_CUDA(0);
            session = new InferenceSession(path, opts);
            provider = "CUDA GPU";
        }
        catch
        {
            session = new InferenceSession(path);
            provider = "CPU";
        }

        var meta = session.InputMetadata.First();
        var d = meta.Value.Dimensions;
        int h = d.Length == 4 && d[2] > 0 ? d[2] : 640;
        int w = d.Length == 4 && d[3] > 0 ? d[3] : 640;

        lock (_lock)
        {
            _session?.Dispose();
            _session = session;
            _inputName = meta.Key;
            InputW = w;
            InputH = h;
            _input = new float[3 * w * h];
            ModelName = Path.GetFileName(path);
            Provider = provider;
        }
    }

    public List<PoseDet> Detect(Mat bgr, float confThr, float iouThr, out double ms)
    {
        lock (_lock)
        {
            if (_session == null) throw new InvalidOperationException("No model loaded.");
            var sw = Stopwatch.StartNew();

            int w = bgr.Width, h = bgr.Height;
            float scale = Math.Min((float)InputW / w, (float)InputH / h);
            int nw = Math.Max(1, (int)Math.Round(w * scale));
            int nh = Math.Max(1, (int)Math.Round(h * scale));
            int padX = (InputW - nw) / 2, padY = (InputH - nh) / 2;

            // Letterbox
            using var resized = new Mat();
            Cv2.Resize(bgr, resized, new Size(nw, nh));
            using var canvas = new Mat(new Size(InputW, InputH), MatType.CV_8UC3, new Scalar(114, 114, 114));
            using (var roi = new Mat(canvas, new Rect(padX, padY, nw, nh)))
                resized.CopyTo(roi);

            // BGR -> RGB, /255, HWC -> CHW
            using var blob = OpenCvSharp.Dnn.CvDnn.BlobFromImage(canvas, 1 / 255.0, new Size(InputW, InputH), new Scalar(), true, false);
            Marshal.Copy(blob.Data, _input, 0, _input.Length);

            var tensor = new DenseTensor<float>(_input, new[] { 1, 3, InputH, InputW });
            using var results = _session.Run(new[] { NamedOnnxValue.CreateFromTensor(_inputName, tensor) });

            var t = results.First().AsTensor<float>();
            var dims = t.Dimensions.ToArray();
            if (dims.Length != 3) throw new InvalidOperationException("Unexpected model output shape.");
            float[] flat = t.ToArray();

            bool cn = dims[1] < dims[2];            // [1, C, N] (Ultralytics) or [1, N, C]
            int C = cn ? dims[1] : dims[2];
            int N = cn ? dims[2] : dims[1];
            int K = Math.Max(0, (C - 5) / 3);

            float V(int n, int c) => cn ? flat[c * N + n] : flat[n * C + c];

            // Some exports give normalized coordinates
            float maxW = 0;
            for (int n = 0; n < N; n++) maxW = Math.Max(maxW, V(n, 2));
            float mulX = maxW <= 1.5f ? InputW : 1f;
            float mulY = maxW <= 1.5f ? InputH : 1f;

            var cands = new List<PoseDet>();
            for (int n = 0; n < N; n++)
            {
                float conf = V(n, 4);
                if (conf < confThr) continue;

                float cx = V(n, 0) * mulX, cy = V(n, 1) * mulY;
                float bw = V(n, 2) * mulX, bh = V(n, 3) * mulY;

                var det = new PoseDet
                {
                    X1 = Math.Clamp((cx - bw / 2 - padX) / scale, 0, w - 1),
                    Y1 = Math.Clamp((cy - bh / 2 - padY) / scale, 0, h - 1),
                    X2 = Math.Clamp((cx + bw / 2 - padX) / scale, 0, w - 1),
                    Y2 = Math.Clamp((cy + bh / 2 - padY) / scale, 0, h - 1),
                    Conf = conf,
                    Kp = new float[K * 3]
                };
                for (int k = 0; k < K; k++)
                {
                    det.Kp[k * 3 + 0] = (V(n, 5 + k * 3) * mulX - padX) / scale;
                    det.Kp[k * 3 + 1] = (V(n, 6 + k * 3) * mulY - padY) / scale;
                    det.Kp[k * 3 + 2] = V(n, 7 + k * 3);
                }
                cands.Add(det);
            }

            var kept = Nms(cands, iouThr);
            ms = sw.Elapsed.TotalMilliseconds;
            return kept;
        }
    }

    private static List<PoseDet> Nms(List<PoseDet> dets, float iouThr)
    {
        var order = dets.OrderByDescending(d => d.Conf).ToList();
        var removed = new bool[order.Count];
        var keep = new List<PoseDet>();
        for (int i = 0; i < order.Count; i++)
        {
            if (removed[i]) continue;
            keep.Add(order[i]);
            for (int j = i + 1; j < order.Count; j++)
                if (!removed[j] && Iou(order[i], order[j]) > iouThr) removed[j] = true;
        }
        return keep;
    }

    private static float Iou(PoseDet a, PoseDet b)
    {
        float x1 = Math.Max(a.X1, b.X1), y1 = Math.Max(a.Y1, b.Y1);
        float x2 = Math.Min(a.X2, b.X2), y2 = Math.Min(a.Y2, b.Y2);
        float inter = Math.Max(0, x2 - x1) * Math.Max(0, y2 - y1);
        float areaA = (a.X2 - a.X1) * (a.Y2 - a.Y1);
        float areaB = (b.X2 - b.X1) * (b.Y2 - b.Y1);
        return inter / (areaA + areaB - inter + 1e-6f);
    }

    public void Dispose()
    {
        lock (_lock) { _session?.Dispose(); _session = null; }
    }
}

// =====================================================================
//  Drawing (OpenCV, thread-safe, no GDI)
// =====================================================================
internal static class PoseRenderer
{
    private static readonly Scalar Head = new(0, 69, 255);      // OrangeRed (BGR)
    private static readonly Scalar Arm = new(50, 205, 50);      // LimeGreen
    private static readonly Scalar Torso = new(255, 255, 0);    // Cyan
    private static readonly Scalar Leg = new(238, 130, 238);    // Violet

    private static readonly (int a, int b, Scalar c)[] Bones =
    {
        (0,1,Head),(0,2,Head),(1,3,Head),(2,4,Head),
        (5,6,Arm),(5,7,Arm),(7,9,Arm),(6,8,Arm),(8,10,Arm),
        (5,11,Torso),(6,12,Torso),(11,12,Torso),
        (11,13,Leg),(13,15,Leg),(12,14,Leg),(14,16,Leg)
    };

    public static void Annotate(Mat img, List<PoseDet> dets)
    {
        int s = Math.Max(img.Width, img.Height);
        int th = Math.Max(2, s / 500);
        int tth = Math.Max(1, th / 2);
        double fs = Math.Max(0.5, s / 1800.0);
        int radius = Math.Max(3, s / 250);
        var lime = new Scalar(0, 255, 0);
        var font = HersheyFonts.HersheySimplex;

        foreach (var d in dets)
        {
            int x1 = (int)Math.Round(d.X1), y1 = (int)Math.Round(d.Y1);
            int x2 = (int)Math.Round(d.X2), y2 = (int)Math.Round(d.Y2);
            Cv2.Rectangle(img, new Point(x1, y1), new Point(x2, y2), lime, th);

            string label = $"person {d.Conf:F2}";
            var ts = Cv2.GetTextSize(label, font, fs, tth, out int bl);
            int ly = Math.Max(ts.Height + bl + 4, y1);
            Cv2.Rectangle(img, new Point(x1, ly - ts.Height - bl - 4), new Point(x1 + ts.Width + 6, ly), lime, -1);
            Cv2.PutText(img, label, new Point(x1 + 3, ly - bl - 2), font, fs, new Scalar(0, 0, 0), tth);

            int K = d.Kp.Length / 3;
            if (K == 17)
            {
                foreach (var (a, b, c) in Bones)
                {
                    if (d.Kp[a * 3 + 2] < 0.3f || d.Kp[b * 3 + 2] < 0.3f) continue;
                    Cv2.Line(img,
                        new Point((int)d.Kp[a * 3], (int)d.Kp[a * 3 + 1]),
                        new Point((int)d.Kp[b * 3], (int)d.Kp[b * 3 + 1]), c, th + 1);
                }
            }
            for (int k = 0; k < K; k++)
            {
                if (d.Kp[k * 3 + 2] < 0.3f) continue;
                Cv2.Circle(img, new Point((int)d.Kp[k * 3], (int)d.Kp[k * 3 + 1]), radius, new Scalar(0, 0, 255), -1);
            }
        }
    }

    public static void Fps(Mat img, double fps)
    {
        int s = Math.Max(img.Width, img.Height);
        double fs = Math.Max(0.6, s / 1200.0);
        int th = Math.Max(2, s / 600);
        string t = $"FPS: {fps:F1}";
        var sz = Cv2.GetTextSize(t, HersheyFonts.HersheySimplex, fs, th, out int bl);
        Cv2.Rectangle(img, new Point(8, 8), new Point(8 + sz.Width + 16, 8 + sz.Height + bl + 16), new Scalar(0, 0, 0), -1);
        Cv2.PutText(img, t, new Point(16, 16 + sz.Height), HersheyFonts.HersheySimplex, fs, new Scalar(0, 255, 0), th);
    }
}

// =====================================================================
//  Main window: all UI logic
// =====================================================================
public sealed partial class MainWindow : Window
{
    private enum Mode { Image, Webcam, Video, Folder }

    private static readonly string[] ImageExts = { ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff" };
    private const string DefaultModel = "yolo11n-pose.onnx";

    private readonly PoseEngine _engine = new();
    private readonly IntPtr _hwnd;
    private readonly object _frameLock = new();
    private readonly DispatcherTimer _debounce = new() { Interval = TimeSpan.FromMilliseconds(350) };

    private volatile float _conf = 0.5f;
    private volatile float _iou = 0.5f;
    private Mode _mode = Mode.Image;
    private bool _busy;
    private bool _suppressCam;

    private Mat? _lastResult;                 // annotated result (no FPS overlay)
    private WriteableBitmap? _wb;
    private int _uiBusy;
    private int _viewGen;

    private CancellationTokenSource? _cts;
    private Task? _streamTask;
    private volatile bool _paused;
    private bool _streaming;

    private List<int> _cameras = new();
    private string? _imagePath;
    private string? _videoPath;
    private string[] _folderFiles = Array.Empty<string>();
    private string[] _folderSel = Array.Empty<string>();

    public MainWindow()
    {
        _debounce.Tick += (_, _) => { _debounce.Stop(); _ = ReinferAsync(); };
        InitializeComponent();

        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);
        _hwnd = WindowNative.GetWindowHandle(this);

        if (AppWindow.Presenter is OverlappedPresenter p) p.Maximize();   // maximize on open
        Closed += (_, _) => { _cts?.Cancel(); _engine.Dispose(); };
    }

    // ------------------------------------------------------------ startup
    private async void Root_Loaded(object sender, RoutedEventArgs e)
    {
        Nav.SelectedItem = Nav.MenuItems[0];

        string def = Path.Combine(AppContext.BaseDirectory, DefaultModel);
        if (File.Exists(def)) await LoadModelAsync(def);
        else Notify(InfoBarSeverity.Informational, "No model loaded",
                    $"Click “Load model (ONNX)” or place {DefaultModel} next to the executable.");
    }

    // ------------------------------------------------------------ navigation
    private async void Nav_SelectionChanged(NavigationView sender, NavigationViewSelectionChangedEventArgs args)
    {
        if (args.SelectedItemContainer?.Tag is not string tag) return;

        await StopStreamAsync();
        _mode = Enum.Parse<Mode>(tag);
        _imagePath = null; _videoPath = null;
        _folderFiles = Array.Empty<string>(); _folderSel = Array.Empty<string>();

        ImagePanel.Visibility = _mode == Mode.Image ? Visibility.Visible : Visibility.Collapsed;
        WebcamPanel.Visibility = _mode == Mode.Webcam ? Visibility.Visible : Visibility.Collapsed;
        VideoPanel.Visibility = _mode == Mode.Video ? Visibility.Visible : Visibility.Collapsed;
        FolderPanel.Visibility = _mode == Mode.Folder ? Visibility.Visible : Visibility.Collapsed;
        VideoProgress.Visibility = _mode == Mode.Video ? Visibility.Visible : Visibility.Collapsed;

        (ModeCardTitle.Text, ModeSubtitle.Text, PlaceholderText.Text) = _mode switch
        {
            Mode.Image => ("IMAGE INFERENCE", "Pick an image – pose estimation runs immediately.", "Load an image to start"),
            Mode.Webcam => ("WEBCAM INFERENCE", "Live pose estimation from a built-in or USB camera.", "Press “Start webcam”"),
            Mode.Video => ("VIDEO INFERENCE", "Play a video file with live pose overlay.", "Select a video to start"),
            _ => ("FOLDER INFERENCE", "Random 4-image grid, inferred instantly.", "Load a folder to start"),
        };

        ClearView();
        UpdateButtons();
        SetStatus("Ready");

        if (_mode == Mode.Webcam && _cameras.Count == 0) await RescanAsync();
    }

    // ------------------------------------------------------------ model & sliders
    private async void LoadModel_Click(object sender, RoutedEventArgs e)
    {
        var f = await PickFileAsync(".onnx");
        if (f == null) return;
        await LoadModelAsync(f.Path);
    }

    private async Task LoadModelAsync(string path)
    {
        if (_busy) return;
        SetBusy(true, "Loading model…");
        try
        {
            await Task.Run(() => _engine.Load(path));
            ModelNameText.Text = _engine.ModelName;
            ProviderText.Text = $"Runtime: {_engine.Provider} · input {_engine.InputW}×{_engine.InputH}";
            StatusProvider.Text = $"Runtime: {_engine.Provider}";
            StatusModel.Text = $"Model: {_engine.ModelName}";
            SetStatus($"Model loaded ({_engine.Provider})");
            if (_engine.Provider == "CPU")
                Notify(InfoBarSeverity.Warning, "Running on CPU",
                       "CUDA could not be initialised (check CUDA 12 / cuDNN 9 installation). Inference will be slower.");
            else Notice.IsOpen = false;
            _ = ReinferAsync();
        }
        catch (Exception ex)
        {
            Notify(InfoBarSeverity.Error, "Could not load model", ex.Message);
        }
        finally { SetBusy(false); }
    }

    private void Conf_ValueChanged(object sender, Microsoft.UI.Xaml.Controls.Primitives.RangeBaseValueChangedEventArgs e)
    {
        _conf = (float)e.NewValue;
        if (ConfValue != null) ConfValue.Text = _conf.ToString("F2");
        _debounce.Stop(); _debounce.Start();
    }

    private void Iou_ValueChanged(object sender, Microsoft.UI.Xaml.Controls.Primitives.RangeBaseValueChangedEventArgs e)
    {
        _iou = (float)e.NewValue;
        if (IouValue != null) IouValue.Text = _iou.ToString("F2");
        _debounce.Stop(); _debounce.Start();
    }

    private async Task ReinferAsync()
    {
        if (_busy || _streaming || !_engine.IsLoaded) return;
        if (_mode == Mode.Image && _imagePath != null) await InferImageAsync(_imagePath);
        else if (_mode == Mode.Folder && _folderSel.Length > 0) await RunFolderAsync(false);
    }

    // ------------------------------------------------------------ IMAGE
    private async void LoadImage_Click(object sender, RoutedEventArgs e)
    {
        if (!EnsureModel()) return;
        var f = await PickFileAsync(ImageExts);
        if (f == null) return;
        _imagePath = f.Path;
        await InferImageAsync(f.Path);
    }

    private async Task InferImageAsync(string path)
    {
        if (_busy) return;
        SetBusy(true, "Running inference…");
        try
        {
            var (result, count, ms) = await Task.Run(() =>
            {
                using var src = Cv2.ImDecode(File.ReadAllBytes(path), ImreadModes.Color);
                if (src.Empty()) throw new InvalidDataException("Could not decode the image.");
                var dets = _engine.Detect(src, _conf, _iou, out double t);
                PoseRenderer.Annotate(src, dets);
                return (src.Clone(), dets.Count, t);
            });
            SetResult(result);
            ShowBgrUi(result);
            StatusPeople.Text = $"People: {count}";
            StatusInfer.Text = $"Inference: {ms:F0} ms";
            StatusFps.Text = "FPS: —";
            SetStatus($"{Path.GetFileName(path)} – {count} person(s) detected");
        }
        catch (Exception ex) { Notify(InfoBarSeverity.Error, "Inference failed", ex.Message); }
        finally { SetBusy(false); UpdateButtons(); }
    }

    private void ClearImage_Click(object sender, RoutedEventArgs e)
    {
        _imagePath = null;
        ClearView(); UpdateButtons(); SetStatus("Cleared");
    }

    // ------------------------------------------------------------ SAVE (image + folder)
    private async void SaveResult_Click(object sender, RoutedEventArgs e)
    {
        Mat? copy;
        lock (_frameLock) copy = _lastResult?.Clone();
        if (copy == null) { Notify(InfoBarSeverity.Informational, "Nothing to save", "Run an inference first."); return; }

        var picker = new FileSavePicker();
        InitializeWithWindow.Initialize(picker, _hwnd);
        picker.SuggestedFileName = $"pose_{DateTime.Now:yyyyMMdd_HHmmss}";
        picker.FileTypeChoices.Add("PNG image", new List<string> { ".png" });
        picker.FileTypeChoices.Add("JPEG image", new List<string> { ".jpg" });
        var file = await picker.PickSaveFileAsync();
        if (file == null) { copy.Dispose(); return; }

        try
        {
            await Task.Run(() => { SaveMat(copy, file.Path); copy.Dispose(); });
            Notify(InfoBarSeverity.Success, "Saved", file.Path);
            SetStatus("Result saved");
        }
        catch (Exception ex) { Notify(InfoBarSeverity.Error, "Save failed", ex.Message); }
    }

    private static void SaveMat(Mat m, string path)
    {
        string ext = Path.GetExtension(path);
        if (string.IsNullOrEmpty(ext)) ext = ".png";
        Cv2.ImEncode(ext, m, out byte[] buf);
        File.WriteAllBytes(path, buf);
    }

    // ------------------------------------------------------------ WEBCAM
    private async void StartCam_Click(object sender, RoutedEventArgs e)
    {
        if (!EnsureModel()) return;
        if (_cameras.Count == 0) await RescanAsync();
        if (_cameras.Count == 0)
        {
            Notify(InfoBarSeverity.Warning, "No camera found", "Connect a camera and press Rescan.");
            return;
        }
        await StartStreamAsync(false);
    }

    private async void StopCam_Click(object sender, RoutedEventArgs e)
    {
        await StopStreamAsync(); UpdateButtons(); SetStatus("Webcam stopped");
    }

    private async void ClearCam_Click(object sender, RoutedEventArgs e)
    {
        await StopStreamAsync(); ClearView(); UpdateButtons(); SetStatus("Cleared");
    }

    private void SwapCam_Click(object sender, RoutedEventArgs e)
    {
        if (_cameras.Count < 2)
        {
            Notify(InfoBarSeverity.Informational, "Only one camera", "Connect another camera and press Rescan.");
            return;
        }
        CameraCombo.SelectedIndex = (CameraCombo.SelectedIndex + 1) % _cameras.Count; // restarts if streaming
    }

    private async void CameraCombo_SelectionChanged(object sender, SelectionChangedEventArgs e)
    {
        if (_suppressCam || _mode != Mode.Webcam || CameraCombo.SelectedIndex < 0) return;
        if (_streaming) await StartStreamAsync(false);
    }

    private async void Rescan_Click(object sender, RoutedEventArgs e) => await RescanAsync();

    private async Task RescanAsync()
    {
        if (_busy) return;
        await StopStreamAsync();
        SetBusy(true, "Scanning for cameras…");
        try
        {
            var found = await Task.Run(() =>
            {
                var list = new List<int>();
                for (int i = 0; i < 6; i++)
                {
                    try
                    {
                        using var c = new VideoCapture(i, VideoCaptureAPIs.DSHOW);
                        if (c.IsOpened()) list.Add(i);
                    }
                    catch { }
                }
                return list;
            });

            _cameras = found;
            _suppressCam = true;
            CameraCombo.Items.Clear();
            foreach (int i in _cameras) CameraCombo.Items.Add($"Camera {i}");
            if (_cameras.Count > 0) CameraCombo.SelectedIndex = 0;
            _suppressCam = false;

            SetStatus(_cameras.Count == 0 ? "No cameras found" : $"{_cameras.Count} camera(s) found");
        }
        finally { SetBusy(false); UpdateButtons(); }
    }

    private async void Capture_Click(object sender, RoutedEventArgs e)
    {
        Mat? copy;
        lock (_frameLock) copy = _lastResult?.Clone();
        if (copy == null) { Notify(InfoBarSeverity.Informational, "No frame", "Start the webcam first."); return; }

        string dir = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.MyPictures), "Makers Pose");
        Directory.CreateDirectory(dir);
        string path = Path.Combine(dir, $"capture_{DateTime.Now:yyyyMMdd_HHmmss}.png");
        try
        {
            await Task.Run(() => { SaveMat(copy, path); copy.Dispose(); });
            Notify(InfoBarSeverity.Success, "Frame captured", path);
            SetStatus("Frame captured");
        }
        catch (Exception ex) { Notify(InfoBarSeverity.Error, "Capture failed", ex.Message); }
    }

    // ------------------------------------------------------------ VIDEO
    private async void SelectVideo_Click(object sender, RoutedEventArgs e)
    {
        if (!EnsureModel()) return;
        var f = await PickFileAsync(".mp4", ".avi", ".mov", ".mkv", ".wmv", ".webm");
        if (f == null) return;
        _videoPath = f.Path;
        await StartStreamAsync(true);
    }

    private async void PlayPause_Click(object sender, RoutedEventArgs e)
    {
        if (_streaming)
        {
            _paused = !_paused;
            UpdateButtons();
            SetStatus(_paused ? "Paused" : "Playing");
            return;
        }
        if (_videoPath == null || !EnsureModel()) return;
        await StartStreamAsync(true);
    }

    private async void StopVideo_Click(object sender, RoutedEventArgs e)
    {
        await StopStreamAsync(); UpdateButtons(); SetStatus("Video stopped");
    }

    private async void ClearVideo_Click(object sender, RoutedEventArgs e)
    {
        await StopStreamAsync(); _videoPath = null; ClearView(); UpdateButtons(); SetStatus("Cleared");
    }

    // ------------------------------------------------------------ STREAM (webcam + video)
    private async Task StartStreamAsync(bool isVideo)
    {
        await StopStreamAsync();

        int camIdx = 0;
        if (!isVideo)
        {
            if (CameraCombo.SelectedIndex < 0 || CameraCombo.SelectedIndex >= _cameras.Count) return;
            camIdx = _cameras[CameraCombo.SelectedIndex];
        }
        string? vpath = _videoPath;

        _cts = new CancellationTokenSource();
        var ct = _cts.Token;
        _paused = false;
        _streaming = true;
        _streamTask = Task.Run(() => StreamLoop(isVideo, camIdx, vpath, ct));
        UpdateButtons();
        SetStatus(isVideo ? "Playing video…" : $"Streaming Camera {camIdx}…");
    }

    private async Task StopStreamAsync()
    {
        var cts = _cts; var task = _streamTask;
        _cts = null; _streamTask = null; _paused = false;
        cts?.Cancel();
        if (task != null) { try { await task; } catch { } }
        cts?.Dispose();
        _streaming = false;
    }

    private void StreamLoop(bool isVideo, int camIdx, string? vpath, CancellationToken ct)
    {
        VideoCapture? cap = null;
        string? error = null;
        try
        {
            cap = isVideo ? new VideoCapture(vpath!) : new VideoCapture(camIdx, VideoCaptureAPIs.DSHOW);
            if (!cap.IsOpened()) { error = isVideo ? "Cannot open the video file." : $"Cannot open Camera {camIdx}."; return; }

            if (!isVideo)
            {
                cap.Set(VideoCaptureProperties.FrameWidth, 1280);
                cap.Set(VideoCaptureProperties.FrameHeight, 720);
            }

            double srcFps = isVideo ? cap.Fps : 0;
            double frameMs = srcFps > 1 ? 1000.0 / srcFps : 0;
            double total = isVideo ? cap.FrameCount : 0;

            using var frame = new Mat();
            var sw = new Stopwatch();
            double fps = 0;
            int failures = 0;

            while (!ct.IsCancellationRequested)
            {
                if (_paused) { Thread.Sleep(30); continue; }

                sw.Restart();
                if (!cap.Read(frame) || frame.Empty())
                {
                    if (isVideo) break;
                    if (++failures > 100) { error = "Camera stopped delivering frames."; break; }
                    Thread.Sleep(10);
                    continue;
                }
                failures = 0;

                var dets = _engine.Detect(frame, _conf, _iou, out double inferMs);
                PoseRenderer.Annotate(frame, dets);

                lock (_frameLock) { _lastResult?.Dispose(); _lastResult = frame.Clone(); }

                double procMs = sw.Elapsed.TotalMilliseconds;
                double inst = 1000.0 / Math.Max(1.0, procMs);
                fps = fps == 0 ? inst : fps * 0.9 + inst * 0.1;
                PoseRenderer.Fps(frame, fps);

                double prog = total > 0 ? 100.0 * cap.PosFrames / total : 0;
                int people = dets.Count;
                double fpsNow = fps;
                PushFrame(frame, () =>
                {
                    StatusFps.Text = $"FPS: {fpsNow:F1}";
                    StatusInfer.Text = $"Inference: {inferMs:F0} ms";
                    StatusPeople.Text = $"People: {people}";
                    if (isVideo) VideoProgress.Value = prog;
                });

                if (frameMs > 0)
                {
                    double wait = frameMs - sw.Elapsed.TotalMilliseconds;
                    if (wait > 1) Thread.Sleep((int)wait);
                }
            }
        }
        catch (Exception ex) { error = ex.Message; }
        finally
        {
            cap?.Dispose();
            if (!ct.IsCancellationRequested)
            {
                bool finishedVideo = isVideo && error == null;
                DispatcherQueue.TryEnqueue(() =>
                {
                    if (_cts?.Token != ct) return;
                    _streaming = false;
                    _paused = false;
                    if (isVideo && error == null) VideoProgress.Value = 100;
                    UpdateButtons();
                    if (error != null) Notify(InfoBarSeverity.Error, "Stream stopped", error);
                    SetStatus(finishedVideo ? "Video finished" : "Stream ended");
                });
            }
        }
    }

    // ------------------------------------------------------------ FOLDER
    private async void LoadFolder_Click(object sender, RoutedEventArgs e)
    {
        if (!EnsureModel()) return;
        var picker = new FolderPicker();
        InitializeWithWindow.Initialize(picker, _hwnd);
        picker.SuggestedStartLocation = PickerLocationId.PicturesLibrary;
        picker.FileTypeFilter.Add("*");
        var folder = await picker.PickSingleFolderAsync();
        if (folder == null) return;

        _folderFiles = Directory.EnumerateFiles(folder.Path)
            .Where(f => ImageExts.Contains(Path.GetExtension(f).ToLowerInvariant()))
            .ToArray();

        if (_folderFiles.Length == 0)
        {
            Notify(InfoBarSeverity.Warning, "No images found", "The selected folder has no supported images.");
            UpdateButtons();
            return;
        }
        Notify(InfoBarSeverity.Informational, "Folder loaded", $"{_folderFiles.Length} images found.");
        await RunFolderAsync(true);
    }

    private async void Shuffle_Click(object sender, RoutedEventArgs e)
    {
        if (!EnsureModel()) return;
        if (_folderFiles.Length == 0) { Notify(InfoBarSeverity.Informational, "No folder", "Load a folder first."); return; }
        await RunFolderAsync(true);
    }

    private async Task RunFolderAsync(bool reshuffle)
    {
        if (_busy) return;
        if (reshuffle) _folderSel = _folderFiles.OrderBy(_ => Random.Shared.Next()).Take(4).ToArray();
        var files = _folderSel;

        // Render the grid at the viewer's real pixel size -> 1:1 mapping, sharp result
        double rs = Root.XamlRoot?.RasterizationScale ?? 1.0;
        var host = (FrameworkElement)MainImage.Parent;
        int gw = (int)(host.ActualWidth * rs), gh = (int)(host.ActualHeight * rs);
        if (gw < 400 || gh < 300) { gw = 1600; gh = 900; }
        gw = Math.Min(gw, 3840) & ~1;
        gh = Math.Min(gh, 2160) & ~1;

        SetBusy(true, "Running inference on 4 images…");
        try
        {
            var (grid, people, ms) = await Task.Run(() =>
            {
                var sw = Stopwatch.StartNew();
                var g = BuildGrid(files, gw, gh, out int total);
                return (g, total, sw.Elapsed.TotalMilliseconds);
            });
            SetResult(grid);
            ShowBgrUi(grid);
            StatusPeople.Text = $"People: {people}";
            StatusInfer.Text = $"Inference: {ms:F0} ms (grid)";
            StatusFps.Text = "FPS: —";
            SetStatus($"Grid of {files.Length} images – {people} person(s) detected");
        }
        catch (Exception ex) { Notify(InfoBarSeverity.Error, "Folder inference failed", ex.Message); }
        finally { SetBusy(false); UpdateButtons(); }
    }

    private Mat BuildGrid(string[] files, int gw, int gh, out int totalPeople)
    {
        const int cols = 2, rows = 2, gap = 8;
        int cw = gw / cols, ch = gh / rows;
        var grid = new Mat(new Size(cw * cols, ch * rows), MatType.CV_8UC3, new Scalar(248, 242, 238)); // #EEF2F8
        totalPeople = 0;

        for (int i = 0; i < files.Length && i < cols * rows; i++)
        {
            try
            {
                using var src = Cv2.ImDecode(File.ReadAllBytes(files[i]), ImreadModes.Color);
                if (src.Empty()) continue;

                var dets = _engine.Detect(src, _conf, _iou, out _);
                totalPeople += dets.Count;

                // Resize FIRST, then draw at final size -> crisp lines and text
                double r = Math.Min((double)(cw - 2 * gap) / src.Width, (double)(ch - 2 * gap) / src.Height);
                int w = Math.Max(1, (int)(src.Width * r)), h = Math.Max(1, (int)(src.Height * r));
                using var small = new Mat();
                Cv2.Resize(src, small, new Size(w, h), 0, 0, r < 1 ? InterpolationFlags.Area : InterpolationFlags.Cubic);

                float fr = (float)r;
                var scaled = dets.Select(d => new PoseDet
                {
                    X1 = d.X1 * fr, Y1 = d.Y1 * fr, X2 = d.X2 * fr, Y2 = d.Y2 * fr, Conf = d.Conf,
                    Kp = d.Kp.Select((v, idx) => idx % 3 == 2 ? v : v * fr).ToArray()
                }).ToList();
                PoseRenderer.Annotate(small, scaled);

                int x0 = (i % cols) * cw, y0 = (i / cols) * ch;
                int x = x0 + (cw - w) / 2, y = y0 + (ch - h) / 2;
                using (var roi = new Mat(grid, new Rect(x, y, w, h))) small.CopyTo(roi);

                // index chip
                string tag = $"#{i + 1}  {dets.Count} person";
                double fs = Math.Max(0.6, ch / 800.0);
                var ts = Cv2.GetTextSize(tag, HersheyFonts.HersheySimplex, fs, 2, out int bl);
                Cv2.Rectangle(grid, new Point(x0 + 8, y0 + 8), new Point(x0 + 8 + ts.Width + 16, y0 + 8 + ts.Height + bl + 12),
                              new Scalar(237, 111, 47), -1);
                Cv2.PutText(grid, tag, new Point(x0 + 16, y0 + 14 + ts.Height), HersheyFonts.HersheySimplex, fs,
                            new Scalar(255, 255, 255), 2);
            }
            catch { /* skip unreadable image */ }
        }
        return grid;
    }

    private void ClearFolder_Click(object sender, RoutedEventArgs e)
    {
        _folderFiles = Array.Empty<string>(); _folderSel = Array.Empty<string>();
        ClearView(); UpdateButtons(); SetStatus("Cleared");
    }

    // ------------------------------------------------------------ display helpers
    private static (byte[] bytes, int w, int h) ToBgra(Mat bgr)
    {
        using var m = new Mat();
        Cv2.CvtColor(bgr, m, ColorConversionCodes.BGR2BGRA);
        var b = new byte[m.Width * m.Height * 4];
        Marshal.Copy(m.Data, b, 0, b.Length);
        return (b, m.Width, m.Height);
    }

    private void Render(byte[] bytes, int w, int h)
    {
        if (_wb == null || _wb.PixelWidth != w || _wb.PixelHeight != h)
        {
            _wb = new WriteableBitmap(w, h);
            MainImage.Source = _wb;
        }
        using (var s = _wb.PixelBuffer.AsStream())
            s.Write(bytes, 0, bytes.Length);
        _wb.Invalidate();
        Placeholder.Visibility = Visibility.Collapsed;
        StatusRes.Text = $"{w}×{h}";
    }

    private void ShowBgrUi(Mat bgr)
    {
        var (b, w, h) = ToBgra(bgr);
        Render(b, w, h);
    }

    // Called from a background thread; drops frames when the UI is still busy.
    private void PushFrame(Mat bgr, Action? extra = null)
    {
        if (Volatile.Read(ref _uiBusy) != 0) return;
        var (b, w, h) = ToBgra(bgr);
        if (Interlocked.CompareExchange(ref _uiBusy, 1, 0) != 0) return;
        int gen = _viewGen;
        bool queued = DispatcherQueue.TryEnqueue(() =>
        {
            try
            {
                if (gen == _viewGen) { Render(b, w, h); extra?.Invoke(); }
            }
            finally { Volatile.Write(ref _uiBusy, 0); }
        });
        if (!queued) Volatile.Write(ref _uiBusy, 0);
    }

    private void SetResult(Mat m)
    {
        lock (_frameLock) { _lastResult?.Dispose(); _lastResult = m; }
    }

    private void ClearView()
    {
        _viewGen++;
        MainImage.Source = null;
        _wb = null;
        Placeholder.Visibility = Visibility.Visible;
        lock (_frameLock) { _lastResult?.Dispose(); _lastResult = null; }
        VideoProgress.Value = 0;
        StatusFps.Text = "FPS: —";
        StatusInfer.Text = "Inference: —";
        StatusPeople.Text = "People: —";
        StatusRes.Text = "—";
    }

    // ------------------------------------------------------------ UI state helpers
    private bool HasResult() { lock (_frameLock) return _lastResult != null; }

    private void UpdateButtons()
    {
        bool has = HasResult();

        BtnSaveImage.IsEnabled = has;
        BtnClearImage.IsEnabled = has;

        BtnStartCam.IsEnabled = !_streaming;
        BtnStopCam.IsEnabled = _streaming;
        BtnSwapCam.IsEnabled = _cameras.Count > 1;
        BtnCapture.IsEnabled = _streaming;
        BtnClearCam.IsEnabled = _streaming || has;
        CameraCombo.IsEnabled = _cameras.Count > 0;

        BtnPlayPause.IsEnabled = _videoPath != null;
        BtnStopVideo.IsEnabled = _streaming;
        BtnClearVideo.IsEnabled = _videoPath != null || has;
        bool playing = _streaming && !_paused;
        PlayPauseIcon.Glyph = playing ? "\uE769" : "\uE768";
        PlayPauseText.Text = playing ? "Pause" : "Play";

        BtnShuffle.IsEnabled = _folderFiles.Length > 0;
        BtnSaveFolder.IsEnabled = has;
        BtnClearFolder.IsEnabled = _folderFiles.Length > 0 || has;
    }

    private bool EnsureModel()
    {
        if (_engine.IsLoaded) return true;
        Notify(InfoBarSeverity.Warning, "No model loaded", "Click “Load model (ONNX)” first.");
        return false;
    }

    private void SetBusy(bool on, string text = "")
    {
        _busy = on;
        BusyText.Text = text;
        BusyOverlay.Visibility = on ? Visibility.Visible : Visibility.Collapsed;
        BusyRing.IsActive = on;
    }

    private void SetStatus(string text) => StatusText.Text = text;

    private void Notify(InfoBarSeverity severity, string title, string message)
    {
        Notice.Severity = severity;
        Notice.Title = title;
        Notice.Message = message;
        Notice.IsOpen = true;
    }

    private async Task<Windows.Storage.StorageFile?> PickFileAsync(params string[] extensions)
    {
        var picker = new FileOpenPicker();
        InitializeWithWindow.Initialize(picker, _hwnd);
        picker.SuggestedStartLocation = PickerLocationId.PicturesLibrary;
        foreach (var ext in extensions) picker.FileTypeFilter.Add(ext);
        return await picker.PickSingleFileAsync();
    }
}