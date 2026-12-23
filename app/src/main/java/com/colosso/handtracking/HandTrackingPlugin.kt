package com.colosso.handtracking

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.*
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.os.SystemClock
import android.util.Range
import android.util.Size
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarker
import com.google.mediapipe.tasks.vision.handlandmarker.HandLandmarkerResult
import org.godotengine.godot.Godot
import org.godotengine.godot.plugin.GodotPlugin
import org.godotengine.godot.plugin.SignalInfo
import org.godotengine.godot.plugin.UsedByGodot
import java.util.concurrent.Executors
import kotlin.math.atan

@androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
class HandTrackingPlugin(godot: Godot) : GodotPlugin(godot) {
    private val worker = Executors.newSingleThreadExecutor()
    private var landmarker: HandLandmarker? = null          // usado só na thread worker
    private var provider: ProcessCameraProvider? = null
    private var raw: Bitmap? = null
    private var upright: Bitmap? = null
    @Volatile private var busyUntil = 0L                    // 1 quadro por vez (com prazo)
    @Volatile private var running = false
    @Volatile private var fovH = 1.2f
    @Volatile private var aspect = 1.333f
    private var numHands = 2                                // use 1 para poupar bateria
    private var lastTs = 0L
    private val EXPOSICAO_CURTA = true                    // mude para false se ficar escuro

    override fun getPluginName() = "HandTracking"
    override fun getPluginSignals() = setOf(
        SignalInfo("hands_detected", FloatArray::class.java, Integer::class.javaObjectType),
        SignalInfo("tracking_status", String::class.java))

    @UsedByGodot
    fun startTracking(hands: Int) {
        val act = activity ?: return
        numHands = hands.coerceIn(1, 2)
        running = true
        if (ContextCompat.checkSelfPermission(act, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            act.requestPermissions(arrayOf(Manifest.permission.CAMERA), 7001)
            return
        }
        worker.execute {
            if (landmarker == null) landmarker = create(Delegate.GPU) ?: create(Delegate.CPU)
            if (landmarker != null) act.runOnUiThread { openCamera() }
        }
    }

    override fun onMainRequestPermissionsResult(requestCode: Int, permissions: Array<out String>?, grantResults: IntArray?) {
        if (requestCode != 7001) return
        if (grantResults?.firstOrNull() == PackageManager.PERMISSION_GRANTED) startTracking(numHands)
        else status("Permissão de câmera negada")
    }

    @UsedByGodot
    fun stopTracking() {
        running = false
        activity?.runOnUiThread { provider?.unbindAll() }
        worker.execute { landmarker?.close(); landmarker = null; busyUntil = 0L }
    }

    override fun onMainDestroy() { stopTracking(); worker.shutdown() }

    private fun status(s: String) = emitSignal("tracking_status", s)

    private fun create(delegate: Delegate): HandLandmarker? = try {
        val options = HandLandmarker.HandLandmarkerOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath("hand_landmarker.task").setDelegate(delegate).build())
            .setRunningMode(RunningMode.LIVE_STREAM)
            .setNumHands(numHands)
            .setMinHandDetectionConfidence(0.45f)
            .setMinHandPresenceConfidence(0.45f)
            .setMinTrackingConfidence(0.40f)
            .setResultListener { result, _ -> send(result) }
            .setErrorListener { e -> busyUntil = 0L; status("Erro: ${e.message}") }
            .build()
        HandLandmarker.createFromOptions(activity!!, options).also { status("MediaPipe em $delegate") }
    } catch (e: Exception) {
        status("$delegate falhou: ${e.message}")
        null
    }

    private fun characteristics(info: CameraInfo): Pair<Float, Float> {
        val c = Camera2CameraInfo.from(info)
        val focal = c.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)?.minOrNull() ?: 4f
        val sensor = c.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)?.width ?: 5.6f
        return Pair(focal, 2f * atan(sensor / (2f * focal)))
    }

    private fun openCamera() {
        val act = activity ?: return
        val future = ProcessCameraProvider.getInstance(act)
        future.addListener({
            if (!running) return@addListener
            val p = future.get()
            provider = p
            val back = p.availableCameraInfos.filter {
                Camera2CameraInfo.from(it).getCameraCharacteristic(CameraCharacteristics.LENS_FACING) == CameraMetadata.LENS_FACING_BACK
            }
            val best = back.maxByOrNull { characteristics(it).second } ?: return@addListener status("Sem câmera traseira")

            val builder = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setTargetRotation(act.windowManager.defaultDisplay.rotation)
                .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(
                    ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_LOWER_THEN_HIGHER)).build())
            val ext = Camera2Interop.Extender(builder)
            ext.setCaptureRequestOption(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, Range(30, 30))
            val c = Camera2CameraInfo.from(best)
            val minFocus = c.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
            val modes = c.getCameraCharacteristic(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
            if (minFocus >= 2f && modes?.contains(CameraMetadata.CONTROL_AF_MODE_OFF) == true) {
                // foco travado em ~50 cm (2 dioptrias)
                ext.setCaptureRequestOption(CaptureRequest.CONTROL_AF_MODE, CameraMetadata.CONTROL_AF_MODE_OFF)
                ext.setCaptureRequestOption(CaptureRequest.LENS_FOCUS_DISTANCE, 2f)
            }
            // exposição curta: menos borrão com a mão rápida
            val caps = c.getCameraCharacteristic(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES)
            val iso = c.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE)
            if (EXPOSICAO_CURTA && iso != null &&
                caps?.contains(CameraMetadata.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR) == true) {
                ext.setCaptureRequestOption(CaptureRequest.CONTROL_AE_MODE, CameraMetadata.CONTROL_AE_MODE_OFF)
                ext.setCaptureRequestOption(CaptureRequest.SENSOR_EXPOSURE_TIME, 8_000_000L)  // 1/125 s
                ext.setCaptureRequestOption(CaptureRequest.SENSOR_SENSITIVITY, 1200.coerceIn(iso.lower, iso.upper))
                ext.setCaptureRequestOption(CaptureRequest.SENSOR_FRAME_DURATION, 33_333_333L)
            }
            val analysis = builder.build()
            analysis.setAnalyzer(worker, ::analyze)

            p.unbindAll()
            val selector = CameraSelector.Builder().addCameraFilter { list -> list.filter { it == best } }.build()
            val camera = p.bindToLifecycle(act as LifecycleOwner, selector, analysis)
            // muitos celulares escondem a ultrawide atrás de um zoom menor que 1x
            val minZoom = camera.cameraInfo.zoomState.value?.minZoomRatio ?: 1f
            camera.cameraControl.setZoomRatio(minZoom)
            val base = characteristics(best).second
            fovH = 2f * atan(kotlin.math.tan(base / 2f) / minZoom)
            status("Câmera aberta, zoom $minZoom, campo ${Math.toDegrees(fovH.toDouble()).toInt()}°")
        }, ContextCompat.getMainExecutor(act))
    }

    private fun analyze(image: ImageProxy) {
        image.use {
            val detector = landmarker ?: return
            val now = SystemClock.uptimeMillis()
            if (!running || now < busyUntil || now <= lastTs) return
            val plane = it.planes[0]
            val w = plane.rowStride / plane.pixelStride
            var src = raw
            if (src == null || src.width != w || src.height != it.height) {
                src = Bitmap.createBitmap(w, it.height, Bitmap.Config.ARGB_8888); raw = src
            }
            plane.buffer.rewind()
            src!!.copyPixelsFromBuffer(plane.buffer)
            val deg = it.imageInfo.rotationDegrees
            val outW = if (deg % 180 == 0) it.width else it.height
            val outH = if (deg % 180 == 0) it.height else it.width
            var dst = upright
            if (dst == null || dst.width != outW || dst.height != outH) {
                dst = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888); upright = dst
            }
            val m = Matrix()
            m.postTranslate(-it.width / 2f, -it.height / 2f)
            m.postRotate(deg.toFloat())
            m.postTranslate(outW / 2f, outH / 2f)
            Canvas(dst!!).drawBitmap(src, m, null)
            aspect = outW.toFloat() / outH
            lastTs = now
            busyUntil = now + 250
            detector.detectAsync(BitmapImageBuilder(dst).build(), now)
        }
    }

    // [mãos, fov horizontal, aspecto] + por mão: [lado, confiança, 63 normalizados, 63 métricos]
    private fun send(r: HandLandmarkerResult) {
        busyUntil = 0L
        if (!running) return
        val n = r.landmarks().size
        val out = FloatArray(3 + n * 128)
        out[0] = n.toFloat(); out[1] = fovH; out[2] = aspect
        for (h in 0 until n) {
            var i = 3 + h * 128
            val side = r.handednesses()[h][0]
            // o modelo supõe imagem espelhada (selfie); na traseira o rótulo vem invertido
            out[i++] = if (side.categoryName() == "Left") 1f else 0f   // 0 = esquerda, 1 = direita
            out[i++] = side.score()
            for (p in r.landmarks()[h]) { out[i++] = p.x(); out[i++] = p.y(); out[i++] = p.z() }
            for (p in r.worldLandmarks()[h]) { out[i++] = p.x(); out[i++] = p.y(); out[i++] = p.z() }
        }
        emitSignal("hands_detected", out, (SystemClock.uptimeMillis() - r.timestampMs()).toInt())
    }
}
