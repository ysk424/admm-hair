# Bone-Guided Ray Projection

Bone-Guided Ray Projection（BGRP）は、変形三角形メッシュとボーン中心線を使って、
多数の空間点をOptiXで一括分類・投影する独立C++20ライブラリです。XPBD固有の型や
Blender APIには依存しません。

## 判定

各クエリ点 `P` に対して、有効なボーンの `head-tail` 線分上の最近点 `B` を選びます。
前回のボーンは、別のボーンが `bone_hysteresis` 以上近くなるまで維持されます。

最初のレイは有限線分 `P -> B` です。

| 結果 | `Visibility` | 意味 |
|---|---|---|
| 三角形が遮る | `BoneOccluded` | Pからボーンが見えない側 |
| 遮られない | `BoneVisible` | Pからボーンが見える側 |
| PとBがほぼ同一点、またはガイドなし | `Unknown` | 判定不能 |

`BoneVisible` の場合だけ `P` から `P-B` 方向へ2本目のレイを飛ばし、投影先となる
出口面を探します。面が見つからない場合は `has_surface == 0` のままなので、呼び出し側は
補正を行わない、前回値を使う、または別のガイドを試すことができます。

三角形法線は常にBから離れる向きにそろえます。出力には三角形ID、重心座標、面上の点、
外向き法線、符号付き分離距離、clearanceを満たす補正量が含まれます。

## ビルド

必要条件:

- CMake 3.28以上
- C++20コンパイラー
- CUDA Toolkit 12.x
- NVIDIA OptiX SDK 9.1
- R590以上のNVIDIAドライバー

OptiX SDK自体はこのフォルダーに含めません。SDK 9.1を指定して単独で構成できます。

```powershell
cmake -S bone_guided_ray_projection -B build/bgrp `
  -G "Visual Studio 17 2022" -A x64 `
  -DBGRP_OPTIX_ROOT=C:/Users/azoo/git/optix-sdk-9.1.0
cmake --build build/bgrp --config Release --parallel
ctest --test-dir build/bgrp -C Release --output-on-failure
```

65,536点の簡易バッチ計測も実行できます。

```powershell
.\build\bgrp\Release\bgrp_smoke.exe --benchmark
```

既定では共有CUDA Runtimeへリンクします。XPBDのように静的CUDA Runtimeを使うプロジェクトへ
組み込む場合は、構成時に `-DBGRP_CUDA_RUNTIME=Static` を指定できます。MSVCでは既定の
動的CRTに合わせて `LIBCMT` を除外します。アプリケーション全体を `/MT` にする場合は
`-DBGRP_MSVC_DYNAMIC_CRT=OFF` も指定してください。

OptiXデバイスプログラムはビルド時にOptiX IRへ変換され、静的ライブラリへ埋め込まれます。
実行時に `.ptx` や `.optixir` を別途配置する必要はありません。

バージョン付きの単独ソースZIPはリポジトリのルートから次のように生成できます。
ZIPにはビルド生成物やOptiX SDK本体を含めません。

```powershell
.\bone_guided_ray_projection\tools\package_source.ps1
```

インストールして別プロジェクトから使用する場合:

```powershell
cmake --install build/bgrp --config Release --prefix C:/local/bgrp
```

```cmake
find_package(bgrp CONFIG REQUIRED)
target_link_libraries(my_target PRIVATE bgrp::bone_guided_ray_projection)
```

## 最小例

```cpp
#include <bgrp/bone_guided_ray_projection.hpp>

bgrp::Projector projector;
projector.set_mesh(vertices, triangles);   // 一度BUILD
projector.set_bones(bones);

bgrp::ProjectionOptions options;
options.clearance = 0.003f;
options.bone_hysteresis = 0.01f;

std::vector<bgrp::Result> result = projector.project(queries, options);

// 次のアニメーション標本
projector.update_mesh(next_vertices);      // GAS UPDATE
projector.update_bones(next_bones);
```

`project()` はホスト配列を同期的に処理します。既存CUDAソルバーへ組み込む場合は、GPU上の
`Query` / `Result` と同じストリームを `project_device()` に渡すことで、ホスト往復を
避けられます。`update_mesh_device()` と `update_bones_device()` も非同期です。
同じ `Projector` では同一の順序付きストリームを使い、破棄または同期ホストAPI呼び出しの
前に、その外部ストリームを完了させてください。

疎な反復では `Query::enabled = 0` にした要素はガイド選択もレイ追跡も行わず、対応する
`Result` を `Unknown` として返します。配列をGPU上で詰め直さずにアクティブ集合を絞れます。

反復ソルバーでは、サブステップ最初の呼び出しだけ `reselect_bones = 1` として返された
`bone_index` を次の `Query::previous_bone_index` に保存し、残りの接触反復を
`reselect_bones = 0` にすると全ボーン走査を省略できます。

`max_projection_distance = 0` はホストから設定・更新したメッシュ境界箱の対角線を使います。
初期境界を大きく越える変形を `update_mesh_device()` だけで与える場合は、十分な距離を明示して
ください。

## 衝突形状について

OptiXの通常レイは半径ゼロです。有限カプセルへ適用する場合は、軸上を許容誤差以下の間隔で
サンプリングしてください。XPBDの約1cm許容設計では、短いロッドは両端と中央の3点、長い
ロッドは1cm以下の間隔が目安です。

BodyとClothesでは別々の `Projector` を持たせると、GAS、使用ボーン、ボーン履歴、補正順を
独立させられます。短い顔・耳・指ボーンを親へ統合する処理や、スカート用の仮想ガイド生成は
アプリケーション側で行い、BGRPへは最終的な `BoneSegment` 配列だけを渡します。

## ライセンス

BGRPのソースはMIT Licenseです。NVIDIA OptiX SDKとNVIDIAドライバーはNVIDIAの各ライセンスに
従います。OptiX SDKのヘッダーやサンプルコードはこのコンポーネントへ複製していません。
