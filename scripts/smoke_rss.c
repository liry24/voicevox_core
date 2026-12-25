#define _POSIX_C_SOURCE 200809L

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "voicevox_core.h"

static double now_ms(clockid_t clk) {
    struct timespec ts;
    clock_gettime(clk, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void print_rss(const char *stage) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) {
        fprintf(stderr, "failed to open /proc/self/status\n");
        return;
    }
    char line[256];
    long rss_kb = -1;
    long hwm_kb = -1;
    long anon_kb = -1;
    long file_kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "VmRSS:", 6) == 0) {
            sscanf(line + 6, "%ld", &rss_kb);
        } else if (strncmp(line, "VmHWM:", 6) == 0) {
            sscanf(line + 6, "%ld", &hwm_kb);
        } else if (strncmp(line, "RssAnon:", 8) == 0) {
            sscanf(line + 8, "%ld", &anon_kb);
        } else if (strncmp(line, "RssFile:", 8) == 0) {
            sscanf(line + 8, "%ld", &file_kb);
        }
    }
    fclose(f);

    printf("RSS_METRIC stage=%s rss_mb=%.1f hwm_mb=%.1f anon_mb=%.1f file_mb=%.1f\n", stage,
           rss_kb / 1024.0, hwm_kb / 1024.0, anon_kb / 1024.0, file_kb / 1024.0);
    fflush(stdout);
}

static void check(VoicevoxResultCode code, const char *ctx) {
    if (code != VOICEVOX_RESULT_OK) {
        fprintf(stderr, "ERROR [%s]: code=%d msg=%s\n", ctx, (int)code,
                voicevox_error_result_to_message(code));
        exit(1);
    }
}

static int write_wav_file(const char *path, const uint8_t *buf, uintptr_t len) {
    FILE *wf = fopen(path, "wb");
    if (!wf) {
        perror("fopen wav");
        return -1;
    }
    if (fwrite(buf, 1, len, wf) != len) {
        perror("fwrite wav");
        fclose(wf);
        return -1;
    }
    fclose(wf);
    return 0;
}

typedef struct {
    VoicevoxSynthesizer *synth;
    const char *text;
    VoicevoxStyleId style_id;
    pthread_barrier_t *barrier;
    VoicevoxResultCode code;
    const char *failed_step;
    double ttfb_ms;
    double wall_ms;
    uintptr_t pcm_bytes;
} ConcurrentSlotArg;

static void *concurrent_stream_worker(void *arg_ptr) {
    ConcurrentSlotArg *arg = (ConcurrentSlotArg *)arg_ptr;
    arg->code = VOICEVOX_RESULT_OK;
    arg->failed_step = NULL;
    arg->ttfb_ms = -1.0;
    arg->wall_ms = 0.0;
    arg->pcm_bytes = 0;

    pthread_barrier_wait(arg->barrier);
    double w0 = now_ms(CLOCK_MONOTONIC);

    char *query_json = NULL;
    arg->code = voicevox_synthesizer_create_audio_query(arg->synth, arg->text, arg->style_id,
                                                        &query_json);
    if (arg->code != VOICEVOX_RESULT_OK) {
        arg->failed_step = "concurrent_create_audio_query";
        return NULL;
    }

    VoicevoxAudioFeature *feat = NULL;
    arg->code = voicevox_synthesizer_create_audio_feature(
        arg->synth, query_json, arg->style_id, voicevox_make_default_synthesis_options(), &feat);
    voicevox_string_free(query_json);
    if (arg->code != VOICEVOX_RESULT_OK) {
        arg->failed_step = "concurrent_create_audio_feature";
        return NULL;
    }

    uintptr_t total_frames = voicevox_audio_feature_len(feat);
    uintptr_t pos = 0;
    while (pos < total_frames) {
        uintptr_t step = (pos == 0) ? 38 : 188;
        uintptr_t end = pos + step;
        if (end > total_frames) {
            end = total_frames;
        }
        VoicevoxAudioFeatureSlice slice;
        arg->code = voicevox_audio_feature_slice(feat, pos, end, false, true, false, &slice);
        if (arg->code != VOICEVOX_RESULT_OK) {
            arg->failed_step = "concurrent_audio_feature_slice";
            voicevox_audio_feature_delete(feat);
            return NULL;
        }
        uintptr_t pcm_len = 0;
        uint8_t *pcm_ptr = NULL;
        arg->code = voicevox_synthesizer_render(arg->synth, slice, &pcm_len, &pcm_ptr);
        if (arg->code != VOICEVOX_RESULT_OK) {
            arg->failed_step = "concurrent_synthesizer_render";
            voicevox_audio_feature_delete(feat);
            return NULL;
        }
        if (arg->ttfb_ms < 0.0) {
            arg->ttfb_ms = now_ms(CLOCK_MONOTONIC) - w0;
        }
        arg->pcm_bytes += pcm_len;
        if (pcm_ptr != NULL && pcm_ptr != voicevox_empty_bytes) {
            voicevox_bytes_free(pcm_ptr);
        }
        pos = end;
    }

    voicevox_audio_feature_delete(feat);
    arg->wall_ms = now_ms(CLOCK_MONOTONIC) - w0;
    return NULL;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s <ort_so> <dict_dir> <vvm_path> <out_wav> [out_long_wav]\n",
                argv[0]);
        return 2;
    }
    const char *ort_path = argv[1];
    const char *dict_dir = argv[2];
    const char *vvm_path = argv[3];
    const char *out_wav = argv[4];
    const char *out_long_wav = argc >= 6 ? argv[5] : NULL;

    VoicevoxLoadOnnxruntimeOptions ort_opts = voicevox_make_default_load_onnxruntime_options();
    ort_opts.filename = ort_path;
    const VoicevoxOnnxruntime *ort = NULL;
    check(voicevox_onnxruntime_load_once(ort_opts, &ort), "onnxruntime_load_once");

    OpenJtalkRc *ojt = NULL;
    check(voicevox_open_jtalk_rc_new(dict_dir, &ojt), "open_jtalk_rc_new");

    VoicevoxInitializeOptions init_opts = voicevox_make_default_initialize_options();
    init_opts.acceleration_mode = VOICEVOX_ACCELERATION_MODE_CPU;
    init_opts.cpu_num_threads = 2;
    VoicevoxSynthesizer *synth = NULL;
    check(voicevox_synthesizer_new(ort, ojt, init_opts, &synth), "synthesizer_new");

    print_rss("after_init");

    double w0 = now_ms(CLOCK_MONOTONIC);
    double c0 = now_ms(CLOCK_PROCESS_CPUTIME_ID);
    VoicevoxVoiceModelFile *vvm = NULL;
    check(voicevox_voice_model_file_open(vvm_path, &vvm), "voice_model_file_open");
    uint8_t model_id[16];
    voicevox_voice_model_file_id(vvm, &model_id);
    check(voicevox_synthesizer_load_voice_model(synth, vvm,
                                                voicevox_make_default_load_voice_model_options()),
          "load_voice_model");
    voicevox_voice_model_file_delete(vvm);
    printf("PERF_METRIC stage=load_vvm wall_ms=%.1f cpu_ms=%.1f\n",
           now_ms(CLOCK_MONOTONIC) - w0, now_ms(CLOCK_PROCESS_CPUTIME_ID) - c0);

    print_rss("after_load_vvm");

    VoicevoxTtsOptions tts_opts = voicevox_make_default_tts_options();
    uintptr_t wav_len = 0;
    uint8_t *wav_ptr = NULL;
    const char *short_text = "こんにちは、テストです。";
    w0 = now_ms(CLOCK_MONOTONIC);
    c0 = now_ms(CLOCK_PROCESS_CPUTIME_ID);
    check(voicevox_synthesizer_tts(synth, short_text, 3, tts_opts, &wav_len, &wav_ptr),
          "tts_short");
    printf("PERF_METRIC stage=tts_short wall_ms=%.1f cpu_ms=%.1f wav_bytes=%zu\n",
           now_ms(CLOCK_MONOTONIC) - w0, now_ms(CLOCK_PROCESS_CPUTIME_ID) - c0, (size_t)wav_len);
    if (wav_len <= 44) {
        fprintf(stderr, "ERROR: short wav too small\n");
        return 1;
    }
    if (write_wav_file(out_wav, wav_ptr, wav_len) != 0) {
        return 1;
    }
    voicevox_bytes_free(wav_ptr);

    print_rss("after_synth_short");

    const char *long_text =
        "本日は晴天なり。音声合成のメモリ使用量と推論品質を確認するために、"
        "少し長めの日本語テキストを読み上げて、オンデマンド実行環境での"
        "ピークメモリと定常メモリの推移を検証しています。";
    wav_len = 0;
    wav_ptr = NULL;
    w0 = now_ms(CLOCK_MONOTONIC);
    c0 = now_ms(CLOCK_PROCESS_CPUTIME_ID);
    check(voicevox_synthesizer_tts(synth, long_text, 3, tts_opts, &wav_len, &wav_ptr),
          "tts_long");
    printf("PERF_METRIC stage=tts_long wall_ms=%.1f cpu_ms=%.1f wav_bytes=%zu\n",
           now_ms(CLOCK_MONOTONIC) - w0, now_ms(CLOCK_PROCESS_CPUTIME_ID) - c0, (size_t)wav_len);
    if (wav_len <= 44) {
        fprintf(stderr, "ERROR: long wav too small\n");
        return 1;
    }
    if (out_long_wav && write_wav_file(out_long_wav, wav_ptr, wav_len) != 0) {
        return 1;
    }
    uintptr_t expected_long_pcm_bytes = wav_len - 44;
    voicevox_bytes_free(wav_ptr);

    print_rss("after_synth_long");

    /* Verify adaptive streaming render (first chunk 38 frames, subsequent chunks 188 frames) */
    w0 = now_ms(CLOCK_MONOTONIC);
    c0 = now_ms(CLOCK_PROCESS_CPUTIME_ID);
    char *query_json = NULL;
    check(voicevox_synthesizer_create_audio_query(synth, long_text, 3, &query_json),
          "create_audio_query");
    double query_ms = now_ms(CLOCK_MONOTONIC) - w0;

    double f0 = now_ms(CLOCK_MONOTONIC);
    VoicevoxAudioFeature *feat = NULL;
    check(voicevox_synthesizer_create_audio_feature(
              synth, query_json, 3, voicevox_make_default_synthesis_options(), &feat),
          "create_audio_feature");
    double feature_ms = now_ms(CLOCK_MONOTONIC) - f0;
    voicevox_string_free(query_json);

    uintptr_t total_frames = voicevox_audio_feature_len(feat);
    uintptr_t pos = 0;
    uintptr_t total_stream_pcm = 0;
    double ttfb_ms = -1.0;
    double first_render_ms = -1.0;
    while (pos < total_frames) {
        uintptr_t step = (pos == 0) ? 38 : 188;
        uintptr_t end = pos + step;
        if (end > total_frames) {
            end = total_frames;
        }
        VoicevoxAudioFeatureSlice slice;
        check(voicevox_audio_feature_slice(feat, pos, end, false, true, false, &slice),
              "audio_feature_slice");
        uintptr_t pcm_len = 0;
        uint8_t *pcm_ptr = NULL;
        double r0 = now_ms(CLOCK_MONOTONIC);
        check(voicevox_synthesizer_render(synth, slice, &pcm_len, &pcm_ptr), "synthesizer_render");
        if (ttfb_ms < 0.0) {
            double now = now_ms(CLOCK_MONOTONIC);
            first_render_ms = now - r0;
            ttfb_ms = now - w0;
        }
        total_stream_pcm += pcm_len;
        if (pcm_ptr != NULL && pcm_ptr != voicevox_empty_bytes) {
            voicevox_bytes_free(pcm_ptr);
        }
        pos = end;
    }
    voicevox_audio_feature_delete(feat);
    printf("PERF_METRIC stage=adaptive_stream_long ttfb_ms=%.1f query_ms=%.1f feature_ms=%.1f "
           "first_render_ms=%.1f wall_ms=%.1f cpu_ms=%.1f frames=%zu pcm_bytes=%zu\n",
           ttfb_ms, query_ms, feature_ms, first_render_ms, now_ms(CLOCK_MONOTONIC) - w0,
           now_ms(CLOCK_PROCESS_CPUTIME_ID) - c0, (size_t)total_frames, (size_t)total_stream_pcm);
    if (total_stream_pcm != expected_long_pcm_bytes) {
        fprintf(stderr, "ERROR: stream pcm bytes mismatch (%zu vs %zu)\n",
                (size_t)total_stream_pcm, (size_t)expected_long_pcm_bytes);
        return 1;
    }

    print_rss("after_adaptive_stream");

    /* Verify 2-slot concurrent adaptive streaming synthesis (MaxSlots=2 equivalent) */
    pthread_barrier_t barrier;
    if (pthread_barrier_init(&barrier, NULL, 2) != 0) {
        fprintf(stderr, "ERROR: pthread_barrier_init failed\n");
        return 1;
    }
    ConcurrentSlotArg slots[2] = {
        {
            .synth = synth,
            .text = "音声合成の並行実行性能と共有アリーナの競合を確認しています。",
            .style_id = 3,
            .barrier = &barrier,
        },
        {
            .synth = synth,
            .text = "二つのスロットで同時にストリーミング生成を行って遅延を計測します。",
            .style_id = 3,
            .barrier = &barrier,
        },
    };
    pthread_t threads[2];
    w0 = now_ms(CLOCK_MONOTONIC);
    c0 = now_ms(CLOCK_PROCESS_CPUTIME_ID);
    for (int i = 0; i < 2; i++) {
        if (pthread_create(&threads[i], NULL, concurrent_stream_worker, &slots[i]) != 0) {
            fprintf(stderr, "ERROR: pthread_create failed for slot %d\n", i);
            return 1;
        }
    }
    for (int i = 0; i < 2; i++) {
        pthread_join(threads[i], NULL);
    }
    double conc_wall_ms = now_ms(CLOCK_MONOTONIC) - w0;
    double conc_cpu_ms = now_ms(CLOCK_PROCESS_CPUTIME_ID) - c0;
    pthread_barrier_destroy(&barrier);
    for (int i = 0; i < 2; i++) {
        check(slots[i].code, slots[i].failed_step ? slots[i].failed_step : "concurrent_slot");
        if (slots[i].pcm_bytes == 0 || slots[i].ttfb_ms < 0.0) {
            fprintf(stderr, "ERROR: concurrent slot %d produced empty output\n", i);
            return 1;
        }
    }
    double ttfb_max_ms = slots[0].ttfb_ms > slots[1].ttfb_ms ? slots[0].ttfb_ms : slots[1].ttfb_ms;
    double ttfb_avg_ms = 0.5 * (slots[0].ttfb_ms + slots[1].ttfb_ms);
    printf("PERF_METRIC stage=concurrent_2slot wall_ms=%.1f cpu_ms=%.1f ttfb_max_ms=%.1f "
           "ttfb_avg_ms=%.1f slot0_ms=%.1f slot1_ms=%.1f slot0_ttfb_ms=%.1f slot1_ttfb_ms=%.1f\n",
           conc_wall_ms, conc_cpu_ms, ttfb_max_ms, ttfb_avg_ms, slots[0].wall_ms, slots[1].wall_ms,
           slots[0].ttfb_ms, slots[1].ttfb_ms);

    print_rss("after_concurrent_2slot");

    check(voicevox_synthesizer_unload_voice_model(synth, &model_id), "unload_voice_model");
    print_rss("after_unload_immediate");
    sleep(2);
    print_rss("after_unload");

    /* Verify post-unload reload, inference, and second unload (exercises recycled shared arena) */
    VoicevoxVoiceModelFile *vvm2 = NULL;
    check(voicevox_voice_model_file_open(vvm_path, &vvm2), "reload_voice_model_file_open");
    check(voicevox_synthesizer_load_voice_model(synth, vvm2,
                                                voicevox_make_default_load_voice_model_options()),
          "reload_voice_model");
    voicevox_voice_model_file_delete(vvm2);

    wav_len = 0;
    wav_ptr = NULL;
    check(voicevox_synthesizer_tts(synth, short_text, 3, tts_opts, &wav_len, &wav_ptr),
          "tts_after_reload");
    if (wav_len <= 44) {
        fprintf(stderr, "ERROR: post-reload wav too small\n");
        return 1;
    }
    voicevox_bytes_free(wav_ptr);

    check(voicevox_synthesizer_unload_voice_model(synth, &model_id), "unload_voice_model_2");
    print_rss("after_reload_unload_immediate");

    voicevox_synthesizer_delete(synth);
    voicevox_open_jtalk_rc_delete(ojt);
    return 0;
}
