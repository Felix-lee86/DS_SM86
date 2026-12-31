//! 모델 무관 이미지 임베딩 캐시(Basalt-Ada식).
//!
//! 비전 인코더 출력은 `(이미지 바이트, 리사이즈 치수, 모델별 출력 차원)`의 결정론적
//! 순수 함수이므로 캐시와 재인코딩이 비트 동일하다. Muse/Qwen4/Hy41 등 모든 비전
//! 백엔드가 공유한다. 키에 출력 차원을 포함시켜 모델 간 충돌을 막는다.

use sha2::{Digest, Sha256};

/// 이미지 임베딩 캐시: 바이트 예산 LRU + 디스크 오버플로 + 다이제스트 검증 + 핀.
#[derive(Debug)]
pub struct ImageEmbedCache {
    entries: std::collections::HashMap<[u8; 32], CacheEntry>,
    order: std::collections::VecDeque<[u8; 32]>,
    budget_bytes: usize,
    current_bytes: usize,
    pins: std::collections::HashMap<[u8; 32], usize>,
    disk_dir: Option<std::path::PathBuf>,
}

#[derive(Debug, Clone)]
struct CacheEntry {
    embeds: Vec<f32>,
    disk_path: Option<std::path::PathBuf>,
    digest: [u8; 32],
    bytes: usize,
}

impl ImageEmbedCache {
    pub fn new(budget_bytes: usize) -> Self {
        let disk_dir = dirs_next().map(|d| d.join("vision-cache"));
        Self {
            entries: Default::default(),
            order: Default::default(),
            budget_bytes,
            current_bytes: 0,
            pins: Default::default(),
            disk_dir,
        }
    }

    pub fn get(&mut self, key: &[u8; 32]) -> Option<Vec<f32>> {
        // 메모리 히트
        if let Some(entry) = self.entries.get(key) {
            if !entry.embeds.is_empty() {
                let embeds = entry.embeds.clone();
                self.touch(key);
                return Some(embeds);
            }
        }
        // 메모리 미스 → 디스크 오버플로에서 로드 (파일 헤더의 다이제스트로 검증)
        let disk_path = self.disk_dir.as_ref()?.join(disk_name(key));
        let bytes = std::fs::read(&disk_path).ok()?;
        if bytes.len() < 32 {
            return None;
        }
        let stored_digest: [u8; 32] = bytes[..32].try_into().ok()?;
        let payload = &bytes[32..];
        let embeds: Vec<f32> = payload
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let digest: [u8; 32] = Sha256::digest(payload).into();
        if digest != stored_digest {
            let _ = std::fs::remove_file(&disk_path);
            return None;
        }
        let entry_bytes = embeds.len() * 4;
        self.entries.insert(
            *key,
            CacheEntry {
                embeds: embeds.clone(),
                disk_path: Some(disk_path),
                digest,
                bytes: entry_bytes,
            },
        );
        self.current_bytes += entry_bytes;
        self.touch(key);
        self.evict();
        Some(embeds)
    }

    pub fn put(&mut self, key: [u8; 32], embeds: Vec<f32>) {
        let bytes = embeds.len() * 4;
        let payload: Vec<u8> = embeds.iter().flat_map(|f| f.to_le_bytes()).collect();
        let digest: [u8; 32] = Sha256::digest(&payload).into();
        // 디스크에 기록 (헤더 = 다이제스트, 페이로드 = FP32 LE)
        let disk_path = self.disk_dir.as_ref().and_then(|dir| {
            let _ = std::fs::create_dir_all(dir);
            let path = dir.join(disk_name(&key));
            let mut file: Vec<u8> = Vec::with_capacity(32 + payload.len());
            file.extend_from_slice(&digest);
            file.extend_from_slice(&payload);
            std::fs::write(&path, &file).ok()?;
            Some(path)
        });
        if let Some(old) = self.entries.insert(
            key,
            CacheEntry {
                embeds: embeds.clone(),
                disk_path,
                digest,
                bytes,
            },
        ) {
            self.current_bytes -= old.bytes;
        }
        self.current_bytes += bytes;
        self.touch(&key);
        self.evict();
    }

    /// 진행 중 요청이 캐시에서 축출되지 않도록 핀.
    pub fn pin(&mut self, key: &[u8; 32]) {
        *self.pins.entry(*key).or_insert(0) += 1;
    }

    pub fn unpin(&mut self, key: &[u8; 32]) {
        if let Some(c) = self.pins.get_mut(key) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                self.pins.remove(key);
            }
        }
    }

    fn touch(&mut self, key: &[u8; 32]) {
        if let Some(pos) = self.order.iter().position(|k| k == key) {
            self.order.remove(pos);
        }
        self.order.push_back(*key);
    }

    fn evict(&mut self) {
        while self.current_bytes > self.budget_bytes {
            // 핀된 항목은 축출하지 않음
            let victim = self
                .order
                .iter()
                .position(|k| !self.pins.contains_key(k))
                .map(|pos| self.order.remove(pos).unwrap());
            match victim {
                Some(k) => {
                    if let Some(e) = self.entries.remove(&k) {
                        self.current_bytes -= e.bytes;
                        // 디스크 파일은 오버플로 저장으로 유지
                    }
                }
                None => break, // 모두 핀됨
            }
        }
    }
}

fn disk_name(key: &[u8; 32]) -> String {
    format!(
        "{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}{:02x}.sve",
        key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7], key[8], key[9], key[10], key[11], key[12], key[13], key[14], key[15]
    )
}

fn dirs_next() -> Option<std::path::PathBuf> {
    // Basalt-Ada식: TEMP 아래 프로세스별 폴더, OS 정리에 맡김
    Some(std::env::temp_dir().join(format!("ds-sm86-vision-{}", std::process::id())))
}

/// 이미지 임베딩 캐시 키: 원본 바이트(PNG면 원본 해시, 그 외 리사이즈 RGB 해시) + 출력 차원.
/// 출력 차원을 포함시켜 모델 간 키 충돌을 막는다.
pub fn image_embed_key(raw: &[u8], width: usize, height: usize, rgb: &[u8], out_dim: usize) -> [u8; 32] {
    let is_png = raw.len() >= 8 && raw[..8] == [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a];
    let mut h = Sha256::new();
    h.update(out_dim.to_le_bytes());
    if is_png {
        h.update(raw);
    } else {
        // JPEG 등: 리사이즈된 RGB 바이트 직접 해시 + 치수 포함
        h.update(width.to_le_bytes());
        h.update(height.to_le_bytes());
        h.update(rgb);
    }
    h.finalize().into()
}