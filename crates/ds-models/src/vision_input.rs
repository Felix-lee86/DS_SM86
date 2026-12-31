//! 비전 입력 전처리: data URI/Base64 디코드 → 이미지 디코드 → Lanczos3 리사이즈(→ 28 배수 RGB).

use ds_core::ChatImage;
use ds_cuda::vision::muse_glimmer_grid_size;
use image::imageops::FilterType;

/// 요청 이미지 1장의 디코드 후 최대 원본 픽셀 수(디코더 폭탄 방지).
const MAX_SRC_PIXELS: u64 = 64_000_000;

/// 표준 Base64 디코더(공백/개행/패딩 허용, URL-safe 알파벳도 수용).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(input.len() / 4 * 3);
    let (mut acc, mut bits) = (0u32, 0u32);
    for c in input.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => return Err(format!("Base64 문자 오류: 0x{c:02x}")),
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

/// `data:image/...;base64,XXXX` → 바이트. data URI가 아니면 오류(원격 URL 미지원).
pub fn decode_data_uri(url: &str) -> Result<Vec<u8>, String> {
    let rest = url
        .strip_prefix("data:")
        .ok_or("image_url은 data URI(base64)만 지원합니다")?;
    let (meta, data) = rest
        .split_once(',')
        .ok_or("data URI에 ',' 구분자가 없습니다")?;
    if !meta.contains("base64") {
        return Err("data URI는 ;base64 인코딩만 지원합니다".into());
    }
    base64_decode(data)
}

/// 이미지 바이트(PNG/JPEG/WebP/BMP) → Lanczos3로 `muse_glimmer_grid_size` 크기에 맞춘 RGB.
pub fn decode_and_resize(bytes: &[u8], max_tokens: usize) -> Result<ChatImage, String> {
    decode_and_resize_inner(bytes, max_tokens, false)
}

/// 이미지 바이트 → Qwen4 공식 `qwen4_smart_resize` (`factor=32`, Lanczos3) RGB.
pub fn decode_and_resize_qwen4(bytes: &[u8], max_tokens: usize) -> Result<ChatImage, String> {
    decode_and_resize_inner(bytes, max_tokens, true)
}

fn decode_and_resize_inner(bytes: &[u8], max_tokens: usize, is_qwen4: bool) -> Result<ChatImage, String> {
    let img = image::load_from_memory(bytes).map_err(|e| format!("이미지 디코드 실패: {e}"))?;
    let (w, h) = (img.width() as usize, img.height() as usize);
    if w == 0 || h == 0 || (w as u64) * (h as u64) > MAX_SRC_PIXELS {
        return Err(format!("지원하지 않는 이미지 크기 {w}x{h}"));
    }
    let (tw, th) = if is_qwen4 {
        ds_cuda::qwen4_vision::qwen4_smart_resize(w, h, max_tokens)?
    } else {
        muse_glimmer_grid_size(w, h, 28, max_tokens)
    };
    let rgb = img.to_rgb8();
    let rgb = if tw == w && th == h {
        rgb
    } else {
        image::imageops::resize(&rgb, tw as u32, th as u32, FilterType::Lanczos3)
    };
    Ok(ChatImage {
        width: tw,
        height: th,
        rgb: rgb.into_raw(),
        raw: bytes.to_vec(),
    })
}

/// `image_url` 문자열 1건 → 전처리된 이미지(Muse 28배수).
pub fn load_image_url(url: &str, max_tokens: usize) -> Result<ChatImage, String> {
    decode_and_resize(&decode_data_uri(url)?, max_tokens)
}

/// `image_url` 문자열 1건 → 전처리된 이미지(Qwen4 32배수).
pub fn load_image_url_qwen4(url: &str, max_tokens: usize) -> Result<ChatImage, String> {
    decode_and_resize_qwen4(&decode_data_uri(url)?, max_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_roundtrip_cases() {
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("Zg==").unwrap(), b"f");
        assert_eq!(base64_decode("Zm8=").unwrap(), b"fo");
        assert_eq!(base64_decode("Zm9v").unwrap(), b"foo");
        assert_eq!(base64_decode("Zm9v\nYmFy").unwrap(), b"foobar");
        assert_eq!(base64_decode("Zm9vYg").unwrap(), b"foob");
        assert!(base64_decode("Zm9v*").is_err());
    }

    #[test]
    fn data_uri_requires_base64() {
        assert_eq!(decode_data_uri("data:image/png;base64,Zm9v").unwrap(), b"foo");
        assert!(decode_data_uri("http://x/y.png").is_err());
        assert!(decode_data_uri("data:image/png,abc").is_err());
    }

    #[test]
    fn decode_bmp_and_resize_to_multiple_of_28() {
        // 40x30 24bit BMP(전부 빨강)를 직접 만든다.
        let (w, h) = (40u32, 30u32);
        let row = (w * 3).div_ceil(4) * 4;
        let size = 54 + row * h;
        let mut bmp = Vec::new();
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&size.to_le_bytes());
        bmp.extend_from_slice(&[0; 4]);
        bmp.extend_from_slice(&54u32.to_le_bytes());
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&w.to_le_bytes());
        bmp.extend_from_slice(&h.to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&24u16.to_le_bytes());
        bmp.extend_from_slice(&[0; 24]);
        for _ in 0..h {
            for _ in 0..w {
                bmp.extend_from_slice(&[0, 0, 255]);
            }
            bmp.extend(std::iter::repeat(0).take((row - w * 3) as usize));
        }
        let img = decode_and_resize(&bmp, 1024).unwrap();
        assert_eq!(img.width % 28, 0);
        assert_eq!(img.height % 28, 0);
        assert_eq!(img.rgb.len(), img.width * img.height * 3);
        assert_eq!(&img.rgb[..3], &[255, 0, 0]);
        assert!(decode_and_resize(b"not an image", 1024).is_err());
    }
}
