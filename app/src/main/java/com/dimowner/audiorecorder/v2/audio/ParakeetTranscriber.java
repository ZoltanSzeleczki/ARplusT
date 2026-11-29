package com.dimowner.audiorecorder.v2.audio;

import android.content.Context;
import android.media.MediaCodec;
import android.media.MediaExtractor;
import android.media.MediaFormat;
import android.util.Log;

import com.k2fsa.sherpa.onnx.FeatureConfig;
import com.k2fsa.sherpa.onnx.OfflineModelConfig;
import com.k2fsa.sherpa.onnx.OfflineRecognizer;
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig;
import com.k2fsa.sherpa.onnx.OfflineRecognizerResult;
import com.k2fsa.sherpa.onnx.OfflineStream;
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;

/**
 * On-device speech-to-text using the bundled Parakeet v3 int8 model via sherpa-onnx.
 *
 * The model files (encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, tokens.txt) are
 * shipped in the app assets (assets/parakeet-v3-int8/). On first use they are copied to the
 * app's internal files dir because sherpa-onnx needs real file paths.
 *
 * Transcription is user-triggered (Records screen 3-dot menu -> Transcribe). The result is
 * written to a same-named .txt file next to the audio file by
 * {@link com.dimowner.audiorecorder.v2.app.records.RecordsViewModel#transcribeRecord(long)}.
 *
 * Notes:
 *   - sherpa-onnx transducer models expect 16 kHz mono PCM. All audio formats (WAV, M4A/AAC,
 *     3GP) are decoded to PCM with MediaExtractor + MediaCodec and fed chunk-by-chunk to
 *     sherpa-onnx's OfflineStream (which accepts incremental audio via acceptWaveform()).
 *   - The audio is processed in PAUSE-AWARE SEGMENTS: a segment closes at the first silence
 *     (pause) once it has reached 30 s, or at 35 s as a hard cap. Each segment gets a FRESH
 *     OfflineStream: the segment's PCM is fed with acceptWaveform(), then decode() is called,
 *     then the partial result is appended. This is required because the OfflineRecognizer marks
 *     its stream as input-finished internally during decode(); feeding a very long recording
 *     (e.g. 23 minutes) into a single stream makes a later acceptWaveform() abort the process
 *     with "AcceptWaveform called after InputFinished() was called." (measured 2026-11-29 on
 *     the emulator with a 23:46 file). Segmenting also keeps memory bounded (one segment of
 *     16 kHz float samples at a time), which fixes the earlier OOM on long recordings.
 *   - num_threads=2 per the t630 tuning notes, so transcription spikes do not freeze the app.
 *   - The recognizer is created with a null AssetManager because we pass absolute file paths
 *     (supplying an AssetManager with absolute paths makes sherpa-onnx abort).
 *   - Implemented in Java (like Marveenapp's Whisper) because sherpa-onnx ships Kotlin-compiled
 *     classes whose metadata this project's Kotlin compiler cannot read; Java ignores that
 *     metadata and calls the methods directly.
 */
public class ParakeetTranscriber {
    private static final String TAG = "ParakeetTranscriber";
    private static final String MODEL_DIR_NAME = "parakeet-v3-int8";
    private static final String ASSET_MODEL_DIR = "parakeet-v3-int8";
    private static final int SAMPLE_RATE = 16000;
    private static final int CHUNK_SAMPLES = 4096; // samples per MediaCodec output chunk (~256ms at 16kHz)
    // Pause-aware segmentation: a segment closes at the first silence (pause) once it has reached
    // MIN length, or at MAX as a hard cap. A fresh OfflineStream is used per segment; this keeps
    // memory bounded (~2 MB of float PCM) and avoids the "AcceptWaveform after InputFinished" abort
    // on long recordings. Cutting at a pause (not mid-word) keeps the transcript clean at boundaries.
    private static final int SEGMENT_MIN_SAMPLES = 30 * SAMPLE_RATE; // 480000 = 30 s: earliest cut
    private static final int SEGMENT_MAX_SAMPLES = 45 * SAMPLE_RATE; // 720000 = 45 s: hard cap
    private static final int LOUD_WINDOW_SAMPLES = 1600; // 0.1 s at 16 kHz: loudness window
    private static final float LOUD_THRESHOLD = 0.02f; // abs amplitude above this = speech, below = pause

    /**
     * Transcribes [audioFile] and returns the transcript text, or null on failure.
     * Caller is responsible for running this off the main thread.
     *
     * @param languageCode1 primary BCP-47 language code (empty = automatic)
     * @param languageCode2 secondary BCP-47 language code (empty = not set)
     *
     * Note: the bundled sherpa-onnx Parakeet v3 transducer model auto-detects the spoken
     * language natively and exposes no per-call language override in this build, so the
     * language codes are accepted for API compatibility / future use; transcription itself
     * runs with automatic language detection.
     */
    public static String transcribe(Context context, File audioFile, String languageCode1, String languageCode2) {
        OfflineRecognizer recognizer = null;
        try {
            ensureModelCopied(context);
            File modelDir = new File(context.getFilesDir(), MODEL_DIR_NAME);
            recognizer = buildRecognizer(modelDir);

            StringBuilder transcript = new StringBuilder();
            // Decode the audio in time-based segments, each with its own OfflineStream.
            // This avoids both the OOM (one segment in memory at a time) and the
            // "AcceptWaveform after InputFinished" abort on long recordings.
            decodeAndFeedPcm(audioFile, recognizer, transcript);

            String text = transcript.toString().trim();
            return text.isEmpty() ? null : text;
        } catch (Exception e) {
            Log.e(TAG, "Transcription failed", e);
            return null;
        } finally {
            if (recognizer != null) {
                try { recognizer.release(); } catch (Exception ignored) {}
            }
        }
    }

    private static void ensureModelCopied(Context context) {
        File destDir = new File(context.getFilesDir(), MODEL_DIR_NAME);
        File encoder = new File(destDir, "encoder.int8.onnx");
        if (encoder.exists() && encoder.length() > 0) {
            return; // already copied
        }

        destDir.mkdirs();
        String[] assetNames = {
            "encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx", "tokens.txt"
        };
        for (String name : assetNames) {
            copyAsset(context, ASSET_MODEL_DIR + "/" + name, new File(destDir, name));
        }
    }

    private static void copyAsset(Context context, String assetName, File dest) {
        InputStream input = null;
        FileOutputStream output = null;
        try {
            input = context.getAssets().open(assetName);
            output = new FileOutputStream(dest);
            byte[] buffer = new byte[8192];
            int read;
            while ((read = input.read(buffer)) != -1) {
                output.write(buffer, 0, read);
            }
            output.flush();
        } catch (IOException e) {
            Log.e(TAG, "Failed to copy asset " + assetName, e);
        } finally {
            try {
                if (input != null) {
                    input.close();
                }
            } catch (Exception ignored) {
            }
            try {
                if (output != null) {
                    output.close();
                }
            } catch (Exception ignored) {
            }
        }
    }

    private static OfflineRecognizer buildRecognizer(File modelDir) {
        FeatureConfig feat = new FeatureConfig();
        OfflineTransducerModelConfig tr = new OfflineTransducerModelConfig();
        tr.setEncoder(new File(modelDir, "encoder.int8.onnx").getAbsolutePath());
        tr.setDecoder(new File(modelDir, "decoder.int8.onnx").getAbsolutePath());
        tr.setJoiner(new File(modelDir, "joiner.int8.onnx").getAbsolutePath());
        OfflineModelConfig mc = new OfflineModelConfig();
        mc.setTransducer(tr);
        mc.setTokens(new File(modelDir, "tokens.txt").getAbsolutePath());
        mc.setNumThreads(2);
        mc.setProvider("cpu");
        mc.setDebug(false);
        OfflineRecognizerConfig cfg = new OfflineRecognizerConfig();
        cfg.setFeatConfig(feat);
        cfg.setModelConfig(mc);
        cfg.setDecodingMethod("greedy_search");
        // Null AssetManager: we pass absolute file paths. sherpa-onnx aborts when an
        // AssetManager is supplied together with absolute paths.
        return new OfflineRecognizer(null, cfg);
    }

    /**
     * Decode M4A/3GP/WAV audio to 16 kHz mono float PCM via MediaExtractor + MediaCodec,
     * accumulating samples into 30 s segments. Each full segment is transcribed with a fresh
     * OfflineStream and its partial text appended to [out]. The final partial segment is
     * flushed at end-of-stream. Never holds more than one segment in memory at a time.
     */
    private static void decodeAndFeedPcm(File file, OfflineRecognizer recognizer, StringBuilder out) {
        MediaExtractor extractor = new MediaExtractor();
        try {
            extractor.setDataSource(file.getAbsolutePath());
        } catch (IOException e) {
            Log.e(TAG, "setDataSource failed for " + file.getPath(), e);
            return;
        }
        int trackIndex = -1;
        int trackCount = extractor.getTrackCount();
        for (int i = 0; i < trackCount; i++) {
            MediaFormat format = extractor.getTrackFormat(i);
            String mime = format.getString(MediaFormat.KEY_MIME);
            if (mime != null && mime.startsWith("audio/")) {
                trackIndex = i;
                break;
            }
        }
        if (trackIndex < 0) {
            Log.e(TAG, "No audio track in " + file.getPath());
            extractor.release();
            return;
        }
        extractor.selectTrack(trackIndex);
        MediaFormat format = extractor.getTrackFormat(trackIndex);
        String mime = format.getString(MediaFormat.KEY_MIME);
        int inputSampleRate = format.getInteger(MediaFormat.KEY_SAMPLE_RATE);
        int channelCount = format.getInteger(MediaFormat.KEY_CHANNEL_COUNT);
        MediaCodec decoder = null;
        try {
            decoder = MediaCodec.createDecoderByType(mime);
            decoder.configure(format, null, null, 0);
            decoder.start();
            java.nio.ByteBuffer[] inputBuffers = decoder.getInputBuffers();
            java.nio.ByteBuffer[] outputBuffers = decoder.getOutputBuffers();
            MediaCodec.BufferInfo bufferInfo = new MediaCodec.BufferInfo();
            FloatHolder carryOver = new FloatHolder();
            carryOver.value = new float[0];
            // Segment accumulator: resampled 16 kHz mono samples for the current 30 s window.
            SegmentBuffer segment = new SegmentBuffer(
                SEGMENT_MIN_SAMPLES, SEGMENT_MAX_SAMPLES, LOUD_WINDOW_SAMPLES, LOUD_THRESHOLD);
            boolean decoderDone = false;
            boolean outputDone = false;
            long TIMEOUT_US = 10000L;
            while (!outputDone) {
                if (!decoderDone) {
                    int inputBufferIndex = decoder.dequeueInputBuffer(TIMEOUT_US);
                    if (inputBufferIndex >= 0) {
                        java.nio.ByteBuffer inputBuffer = inputBuffers[inputBufferIndex];
                        int sampleSize = extractor.readSampleData(inputBuffer, 0);
                        if (sampleSize < 0) {
                            decoder.queueInputBuffer(
                                inputBufferIndex, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM);
                            decoderDone = true;
                        } else {
                            decoder.queueInputBuffer(
                                inputBufferIndex, 0, sampleSize, extractor.getSampleTime(), 0);
                            extractor.advance();
                        }
                    }
                }
                int outputBufferIndex = decoder.dequeueOutputBuffer(bufferInfo, TIMEOUT_US);
                if (outputBufferIndex >= 0) {
                    java.nio.ByteBuffer outputBuffer = outputBuffers[outputBufferIndex];
                    int size = bufferInfo.size;
                    if (size > 0) {
                        outputBuffer.position(bufferInfo.offset);
                        outputBuffer.limit(bufferInfo.offset + size);
                        byte[] bytes = new byte[size];
                        outputBuffer.get(bytes);
                        // 16-bit PCM little-endian -> float in [-1, 1]
                        float[] pcm = pcm16ToFloat(bytes);
                        // Downmix to mono if stereo
                        float[] mono = downmixToMono(pcm, channelCount);
                        // Resample this chunk from inputSampleRate to 16kHz
                        float[] resampled = resampleChunk(mono, inputSampleRate, SAMPLE_RATE, carryOver);
                        // Append to the current segment; flush+decode when the segment is full.
                        if (resampled.length > 0) {
                            segment.append(resampled, recognizer, out);
                        }
                    }
                    decoder.releaseOutputBuffer(outputBufferIndex, false);
                    if ((bufferInfo.flags & MediaCodec.BUFFER_FLAG_END_OF_STREAM) != 0) {
                        outputDone = true;
                    }
                } else if (outputBufferIndex == MediaCodec.INFO_TRY_AGAIN_LATER) {
                    if (decoderDone) {
                        outputDone = true;
                    }
                }
                // INFO_OUTPUT_BUFFERS_CHANGED and INFO_OUTPUT_FORMAT_CHANGED ignored
            }
            // Feed any remaining carry-over samples into the segment.
            if (carryOver.value.length > 0) {
                segment.append(carryOver.value, recognizer, out);
            }
            // Flush the final partial segment.
            segment.flush(recognizer, out);
            decoder.stop();
            decoder.release();
            extractor.release();
        } catch (Exception e) {
            Log.e(TAG, "MediaCodec decode failed", e);
            try {
                if (decoder != null) {
                    decoder.stop();
                    decoder.release();
                }
            } catch (Exception ignored) {
            }
            extractor.release();
        }
    }

    /**
     * Decodes one segment with a FRESH OfflineStream: feeds the segment's samples, calls
     * decode(), and appends the partial transcript (space-separated) to [out]. A fresh stream
     * per segment is what prevents the "AcceptWaveform after InputFinished" abort.
     */
    private static void decodeSegment(OfflineRecognizer recognizer, float[] samples, StringBuilder out) {
        if (samples.length == 0) {
            return;
        }
        OfflineStream stream = null;
        try {
            stream = recognizer.createStream();
            stream.acceptWaveform(samples, SAMPLE_RATE);
            recognizer.decode(stream);
            OfflineRecognizerResult result = recognizer.getResult(stream);
            String text = result.getText().trim();
            if (!text.isEmpty()) {
                if (out.length() > 0) {
                    out.append(' ');
                }
                out.append(text);
            }
        } catch (Exception e) {
            Log.e(TAG, "decodeSegment failed", e);
        } finally {
            if (stream != null) {
                try { stream.release(); } catch (Exception ignored) {}
            }
        }
    }

    /** Decode 16-bit PCM little-endian bytes to float array in [-1, 1]. */
    private static float[] pcm16ToFloat(byte[] bytes) {
        int len = bytes.length / 2;
        float[] samples = new float[len];
        ByteBuffer bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < len; i++) {
            samples[i] = bb.getShort() / 32768f;
        }
        return samples;
    }

    /** Downmix multi-channel PCM to mono. */
    private static float[] downmixToMono(float[] pcm, int channelCount) {
        if (channelCount <= 1) return pcm;
        int len = pcm.length / channelCount;
        float[] mono = new float[len];
        for (int i = 0; i < len; i++) {
            float sum = 0f;
            for (int c = 0; c < channelCount; c++) {
                sum += pcm[i * channelCount + c];
            }
            mono[i] = sum / channelCount;
        }
        return mono;
    }

    /**
     * Resample [input] from [srcRate] to [dstRate] using linear interpolation.
     * [carryOver] holds unconsumed samples from the previous call; on return it holds
     * any leftovers from this call. Returns the resampled samples to feed onward.
     */
    private static float[] resampleChunk(float[] input, int srcRate, int dstRate, FloatHolder carryOver) {
        // Combine carryOver with new input
        int totalLen = carryOver.value.length + input.length;
        float[] combined = new float[totalLen];
        System.arraycopy(carryOver.value, 0, combined, 0, carryOver.value.length);
        System.arraycopy(input, 0, combined, carryOver.value.length, input.length);

        double ratio = (double) srcRate / dstRate;
        int outLen = (int) Math.floor((double) combined.length / ratio);
        float[] output = new float[outLen];
        int consumed = 0;
        for (int i = 0; i < outLen; i++) {
            double pos = i * ratio;
            int idx = (int) pos;
            if (idx + 1 < combined.length) {
                double frac = pos - idx;
                output[i] = (float) (combined[idx] * (1.0 - frac) + combined[idx + 1] * frac);
                consumed = idx + 1;
            } else {
                output[i] = combined[idx];
                consumed = idx + 1;
            }
        }

        // Leftovers become new carryOver
        int leftOverLen = combined.length - consumed;
        float[] newCarryOver = new float[leftOverLen];
        System.arraycopy(combined, consumed, newCarryOver, 0, leftOverLen);
        carryOver.value = newCarryOver;
        return output;
    }

    /** Holds carry-over samples between resample chunks (mutable reference). */
    private static class FloatHolder {
        float[] value;
    }

    /**
     * Accumulates resampled 16 kHz mono samples and closes a segment at the first pause (silence)
     * once it has reached [minSamples], or at [maxSamples] as a hard cap. Loudness is tracked over
     * short windows ([loudWindowSamples]); a window counts as a pause when no sample in it exceeds
     * [loudThreshold]. When a full segment is ready it is decoded with a fresh stream and the buffer
     * is cleared. Keeps only one segment in memory at a time.
     */
    private static class SegmentBuffer {
        private final int minSamples;
        private final int maxSamples;
        private final int loudWindowSamples;
        private final float loudThreshold;
        private float[] buffer;
        private int length;
        private int windowPos;       // samples accumulated in the current loudness window
        private boolean windowLoud;  // whether the current window contains a loud sample

        SegmentBuffer(int minSamples, int maxSamples, int loudWindowSamples, float loudThreshold) {
            this.minSamples = minSamples;
            this.maxSamples = maxSamples;
            this.loudWindowSamples = loudWindowSamples;
            this.loudThreshold = loudThreshold;
            this.buffer = new float[maxSamples];
            this.length = 0;
            this.windowPos = 0;
            this.windowLoud = false;
        }

        /** Append [in] sample-by-sample, closing the segment at a pause after minSamples (or at maxSamples). */
        void append(float[] in, OfflineRecognizer recognizer, StringBuilder out) {
            for (int i = 0; i < in.length; i++) {
                float s = in[i];
                buffer[length++] = s;
                float a = s < 0f ? -s : s;
                if (a > loudThreshold) {
                    windowLoud = true;
                }
                windowPos++;
                if (windowPos >= loudWindowSamples) {
                    // Window complete: close the segment if it is long enough and this window was a pause.
                    if (length >= minSamples && !windowLoud) {
                        flush(recognizer, out);
                    }
                    windowPos = 0;
                    windowLoud = false;
                }
                // Hard cap: never let a segment grow past maxSamples (mid-window is fine).
                if (length >= maxSamples) {
                    flush(recognizer, out);
                }
            }
        }

        /** Decode whatever is in the buffer (partial or full) and clear it. */
        void flush(OfflineRecognizer recognizer, StringBuilder out) {
            if (length == 0) {
                return;
            }
            float[] segment = new float[length];
            System.arraycopy(buffer, 0, segment, 0, length);
            length = 0;
            windowPos = 0;
            windowLoud = false;
            decodeSegment(recognizer, segment, out);
        }
    }
}