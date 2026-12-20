//! `registry!` 매크로 기반 정적 enum 디스패치 스텁.
//!
//! 런타임 `.so`/`dyn` vtable 없이 `match` 1회로 단형화 루프에 진입한다.
//! 신규 모델 등록은 아래 `registry!` 호출에 1줄만 추가한다.

#[macro_export]
macro_rules! registry {
    ($( $variant:ident => $module:ident ),* $(,)?) => {
        /// 등록된 모델 아키텍처 목록(컴파일 타임 고정).
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum ModelKind {
            $( $variant ),*
        }

        impl ModelKind {
            /// 아키텍처 식별자 문자열로 1회 분기.
            pub fn from_arch_id(arch_id: &str) -> Option<Self> {
                match arch_id {
                    $( stringify!($variant) => Some(Self::$variant), )*
                    _ => None,
                }
            }

            /// 아키텍처 식별자 반환.
            pub fn arch_id(self) -> &'static str {
                match self {
                    $( Self::$variant => stringify!($variant), )*
                }
            }

            /// 등록된 플러그인 폴더 이름 목록.
            pub const PLUGIN_MODULES: &'static [&'static str] = &[ $( stringify!($module) ),* ];
        }
    };
}

crate::registry! {
    Muse => museglimmer,
    Mistral5 => mistral5,
}

// Phase 0-1: 실제 모델 플러그인 폴더(models/<arch>/)는 Phase 1~2에서 추가된다.
