//! `registry!` 매크로 기반 정적 enum 디스패치.
//!
//! 런타임 `.so`/`dyn` vtable 및 힙 할당 없이 `match` 1회로 단형화 루프에 진입한다.
//! 신규 모델 등록은 아래 `registry!` 호출에 1줄만 추가한다.

pub mod muse_glimmer;
pub mod mistral5_nano;

#[macro_export]
macro_rules! registry {
    ($( $variant:ident => $module:ident ),* $(,)?) => {
        /// 등록된 모델 아키텍처 목록(컴파일 타임 고정).
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum ModelKind {
            $( $variant ),*
        }

        /// 로드된 모델 인스턴스(정적 enum, vtable 0개).
        #[derive(Debug)]
        pub enum LoadedModel {
            $(
                $variant(
                    <$crate::models::$module::Plugin as $crate::contract::ModelArch>::Weights
                ),
            )*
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

            /// 정적 단형화 디스패치: 할당 전 메모리 예산 산출.
            pub fn plan_memory(
                self,
                pack: &::ds_core::PackHeader,
                cfg: &$crate::contract::RuntimeConfig,
            ) -> ::ds_core::Result<::ds_core::MemoryBudget> {
                match self {
                    $(
                        Self::$variant => <$crate::models::$module::Plugin as $crate::contract::ModelArch>::plan_memory(pack, cfg),
                    )*
                }
            }

            /// 정적 단형화 디스패치: 모델 로드 1회.
            pub fn load(
                self,
                pack: &::ds_core::PackHeader,
                cfg: &$crate::contract::RuntimeConfig,
            ) -> ::ds_core::Result<LoadedModel> {
                match self {
                    $(
                        Self::$variant => <$crate::models::$module::Plugin as $crate::contract::ModelArch>::load(pack, cfg)
                            .map(|(weights, _plan, _state)| LoadedModel::$variant(weights)),
                    )*
                }
            }
        }
    };
}

crate::registry! {
    Muse => muse_glimmer,
    Mistral5Nano => mistral5_nano,
}
