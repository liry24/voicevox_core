use std::io::Write as _;

use typed_floats::PositiveFinite;

use crate::{FrameAudioQuery, SamplingRate, frame::DEFAULT_SAMPLING_RATE};

use super::talk::ValidatedAudioQuery;

pub(crate) const WAV_PREFIX_LEN: usize = 44;

pub(crate) fn pcm_repeat_count(options: PcmOptions) -> usize {
    let num_channels: u32 = if options.output_stereo { 2 } else { 1 };
    ((options.output_sampling_rate.get().get() / DEFAULT_SAMPLING_RATE) * num_channels) as usize
}

pub(crate) fn pcm_byte_len(num_wave_samples: usize, options: PcmOptions) -> usize {
    num_wave_samples * pcm_repeat_count(options) * 2
}

pub(crate) fn append_s16le_pcm(buf: &mut Vec<u8>, wave: &[f32], options: PcmOptions) {
    let scale = options.volume_scale.get();
    let repeat_count = pcm_repeat_count(options);
    buf.reserve(wave.len() * repeat_count * 2);

    if repeat_count == 1 {
        for &value in wave {
            let v = (value * scale).clamp(-1., 1.);
            let data = (v * 0x7fff as f32) as i16;
            buf.extend_from_slice(&data.to_le_bytes());
        }
    } else {
        for &value in wave {
            let v = (value * scale).clamp(-1., 1.);
            let bytes = ((v * 0x7fff as f32) as i16).to_le_bytes();
            for _ in 0..repeat_count {
                buf.extend_from_slice(&bytes);
            }
        }
    }
}

pub(crate) fn to_s16le_pcm(wave: &[f32], options: PcmOptions) -> Vec<u8> {
    let mut buf = Vec::with_capacity(pcm_byte_len(wave.len(), options));
    append_s16le_pcm(&mut buf, wave, options);
    buf
}

pub(crate) fn to_s16le_wav(wave: &[f32], options: PcmOptions) -> Vec<u8> {
    let pcm_len = pcm_byte_len(wave.len(), options);
    let mut buf = Vec::with_capacity(WAV_PREFIX_LEN + pcm_len);
    buf.extend_from_slice(&s16le_wav_prefix(
        pcm_len,
        options.output_sampling_rate.get().get(),
        options.output_stereo,
    ));
    append_s16le_pcm(&mut buf, wave, options);
    buf
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct PcmOptions {
    volume_scale: PositiveFinite<f32>,
    output_sampling_rate: SamplingRate,
    output_stereo: bool,
}

impl PcmOptions {
    pub(crate) fn sampling_rate(self) -> u32 {
        self.output_sampling_rate.get().get()
    }

    pub(crate) const fn is_stereo(self) -> bool {
        self.output_stereo
    }
}

#[cfg(test)]
impl PcmOptions {
    pub(crate) const DUMMY: Self = Self {
        volume_scale: typed_floats::tf32::ZERO,
        output_sampling_rate: SamplingRate::DEFAULT,
        output_stereo: false,
    };
}

impl ValidatedAudioQuery<'_> {
    pub(crate) fn pcm_options(&self) -> PcmOptions {
        let Self {
            volume_scale,
            output_sampling_rate,
            output_stereo,
            ..
        } = *self;

        PcmOptions {
            volume_scale,
            output_sampling_rate,
            output_stereo,
        }
    }
}

impl FrameAudioQuery {
    pub(crate) fn pcm_options(&self) -> PcmOptions {
        let Self {
            volume_scale,
            output_sampling_rate,
            output_stereo,
            ..
        } = *self;

        PcmOptions {
            volume_scale,
            output_sampling_rate,
            output_stereo,
        }
    }
}

/// 16bit PCMのバイト長に対応したWAVファイルの先頭部分を作成する。
pub(crate) fn s16le_wav_prefix(
    pcm_length: usize,
    sampling_rate: u32,
    is_stereo: bool,
) -> [u8; WAV_PREFIX_LEN] {
    let num_channels: u16 = if is_stereo { 2 } else { 1 };
    let bit_depth: u16 = 16;
    let block_size: u16 = bit_depth * num_channels / 8;

    let bytes_size = pcm_length as u32;
    let wave_size = WAV_PREFIX_LEN as u32 + bytes_size;

    // TODO: `Write`じゃなくて`itertools::chain!`とかでもよいはず
    let mut buf = [0; WAV_PREFIX_LEN];
    let mut cur = &mut buf[..];

    cur.write_all("RIFF".as_bytes()).unwrap();
    cur.write_all(&(wave_size - 8).to_le_bytes()).unwrap();
    cur.write_all("WAVEfmt ".as_bytes()).unwrap();
    cur.write_all(&16_u32.to_le_bytes()).unwrap(); // fmt header length
    cur.write_all(&1_u16.to_le_bytes()).unwrap(); // linear PCM
    cur.write_all(&num_channels.to_le_bytes()).unwrap();
    cur.write_all(&sampling_rate.to_le_bytes()).unwrap();

    let block_rate = sampling_rate * block_size as u32;

    cur.write_all(&block_rate.to_le_bytes()).unwrap();
    cur.write_all(&block_size.to_le_bytes()).unwrap();
    cur.write_all(&bit_depth.to_le_bytes()).unwrap();
    cur.write_all("data".as_bytes()).unwrap();
    cur.write_all(&bytes_size.to_le_bytes()).unwrap();
    assert!(cur.is_empty());
    buf
}

/// 16bit PCMにヘッダを付加しWAVフォーマットのバイナリを生成する。
#[cfg_attr(doc, doc(alias = "voicevox_wav_from_s16le"))]
pub fn wav_from_s16le(pcm: &[u8], sampling_rate: u32, is_stereo: bool) -> Vec<u8> {
    let mut buf = Vec::with_capacity(WAV_PREFIX_LEN + pcm.len());
    buf.extend_from_slice(&s16le_wav_prefix(pcm.len(), sampling_rate, is_stereo));
    buf.extend_from_slice(pcm);
    buf
}

#[cfg(test)]
mod tests {
    use crate::SamplingRate;

    use super::{
        PcmOptions, append_s16le_pcm, pcm_byte_len, to_s16le_pcm, to_s16le_wav, wav_from_s16le,
    };

    #[test]
    fn single_pass_wav_matches_two_step_encoding() {
        let wave = [-1.5_f32, -1.0, -0.25, 0.0, 0.125, 0.75, 1.0, 1.5];
        for rate in [24000_u32, 48000_u32] {
            for stereo in [false, true] {
                let opts = PcmOptions {
                    volume_scale: 0.8_f32.try_into().unwrap(),
                    output_sampling_rate: SamplingRate::new(rate).unwrap(),
                    output_stereo: stereo,
                };
                let pcm = to_s16le_pcm(&wave, opts);
                assert_eq!(pcm.len(), pcm_byte_len(wave.len(), opts));
                let expected = wav_from_s16le(&pcm, rate, stereo);
                let actual = to_s16le_wav(&wave, opts);
                assert_eq!(expected, actual);

                let mut chunked_pcm = Vec::new();
                append_s16le_pcm(&mut chunked_pcm, &wave[..3], opts);
                append_s16le_pcm(&mut chunked_pcm, &wave[3..], opts);
                assert_eq!(pcm, chunked_pcm);
            }
        }
    }
}
