#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "voicevox_core.h"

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

    VoicevoxVoiceModelFile *vvm = NULL;
    check(voicevox_voice_model_file_open(vvm_path, &vvm), "voice_model_file_open");
    uint8_t model_id[16];
    voicevox_voice_model_file_id(vvm, &model_id);
    check(voicevox_synthesizer_load_voice_model(synth, vvm,
                                                voicevox_make_default_load_voice_model_options()),
          "load_voice_model");
    voicevox_voice_model_file_delete(vvm);

    print_rss("after_load_vvm");

    VoicevoxTtsOptions tts_opts = voicevox_make_default_tts_options();
    uintptr_t wav_len = 0;
    uint8_t *wav_ptr = NULL;
    const char *short_text = "こんにちは、テストです。";
    check(voicevox_synthesizer_tts(synth, short_text, 3, tts_opts, &wav_len, &wav_ptr),
          "tts_short");
    printf("SYNTH_SHORT wav_bytes=%zu\n", (size_t)wav_len);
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
    check(voicevox_synthesizer_tts(synth, long_text, 3, tts_opts, &wav_len, &wav_ptr),
          "tts_long");
    printf("SYNTH_LONG wav_bytes=%zu\n", (size_t)wav_len);
    if (wav_len <= 44) {
        fprintf(stderr, "ERROR: long wav too small\n");
        return 1;
    }
    if (out_long_wav && write_wav_file(out_long_wav, wav_ptr, wav_len) != 0) {
        return 1;
    }
    voicevox_bytes_free(wav_ptr);

    print_rss("after_synth_long");

    check(voicevox_synthesizer_unload_voice_model(synth, &model_id), "unload_voice_model");
    print_rss("after_unload_immediate");
    sleep(2);
    print_rss("after_unload");

    voicevox_synthesizer_delete(synth);
    voicevox_open_jtalk_rc_delete(ojt);
    return 0;
}
