# ADMM-Hair 0.1.0 パラメータガイド

0.1.0はCurves点を粒子として直接解くADMMソルバーです（CUDA ABIは0.1.0のまま）。
旧版の剛体ロッド姿勢、角速度、接触後の最大押し戻し、接触面へのロッド回転、
出力姿勢の再構成重みは存在しません。

## Recipes（0.1.0）

シミュレーションの見え方はパラメータ一式（レシピ）でほぼ決まります。Nパネルの
Recipe欄から次ができます。

- **Apply Recipe**: 同梱プリセットを現在のScene設定へ適用
- **Import Recipe**: 外部`.json`から読込
- **Export Recipe**: 現在の物理パラメータを`.json`へ保存

オブジェクト選択とStart/End Frameはレシピに含めません。物理・接触・サブステップ
系のみが対象です。

同梱プリセット:

| ID | 名前 | 意図 |
|---|---|---|
| `default` | Default | 出荷既定。柔らかいBend、軽い減衰 |
| `restrained` | Restrained | 小さな頭振りで水平展開しにくい中庸設定 |
| `anchored` | Anchored | 頭にほぼ追従。Pin長め、減衰強め |
| `soft_flow` | Soft Flow | より柔らかく流れるスタイライズ向け |
| `heavy_wet` | Heavy Wet | 重く湿った髪。密度と減衰が大きい |

JSONスキーマ:

```json
{
  "schema": "admm_hair_recipe",
  "schema_version": 1,
  "name": "My Look",
  "description": "optional",
  "addon_version": "0.1.0",
  "parameters": {
    "linear_density_g_m": 10.0,
    "gravity": [0.0, 0.0, -9.81],
    "global_damping": 0.05
  }
}
```

未知の`parameters`キーは将来互換のため無視します。既知キーが1つも無いファイルは
拒否します。`Global Damping`と`Bend Damping`のUI上限は100まであり、レシピの強い
減衰をそのまま適用できます。

## Dynamics

### Linear Density (g/m)

各辺の質量は`線密度 × Rest Length`です。質量の半分を両端粒子へ配ります。内部粒子は
隣接する2辺から質量を受け取ります。大きいほど重力以外の同じ位置制約に対して動きにくく
なります。

### Gravity / Global Damping / Max Linear Velocity

各サブステップの予測前に、速度へ重力、`1 / (1 + damping × dt)`の減衰、最大速度制限を
順に適用します。ADMMと接触で確定した位置差から、そのサブステップの速度を再構成します。

## ADMM constraints

### Stretch Stiffness 10^N (N/m)

UI値`N`から`stiffness = 10^N`を作ります。各辺に対して

```text
C(x) = |x_b - x_a| - restLength
compliance = 1 / stiffness
alpha = compliance / dt²
```

を用いるADMM距離制約です。偶数・奇数の2色に分け、同じ粒子へ同時書き込みしません。
診断の`max_joint_gap`は互換名であり、0.1.0では最終的な最大辺長誤差を表します。

### Bend Stiffness 10^N / Bend Damping

連続する3点`(i, i+1, i+2)`の両端`i, i+2`間のRest距離をADMMで保ちます。両辺の
長さ制約と組み合わせることで初期曲げ角の大きさを保ちます。粒子鎖には材料ねじり自由度が
ないため、ロッドのねじり制約はありません。Bend Dampingはこの曲げ距離方向の相対速度を
位置制約へ加えます。

### Main Iterations

1回の反復順は次のとおりです。

```text
pin/root target
stretch constraints (2 colors)
bend constraints (3 colors)
predictive Body contacts (2 colors)
predictive Clothes contacts (2 colors)
```

大きいほど伸長・曲げ・接触の同時収束が改善します。

### Pinned Segments

`P > 0`では、各ストランド先頭の`P + 1`点を評価済みCurves位置へ直接設定し、逆質量を
ゼロにします。接触でも移動しません。

`P = 0`では先頭1点をMain反復中だけRoot Targetへ合わせます。候補姿勢の接触修復中は
Root Targetを再強制しません。これによりBody内部へ入る不可能なRoot Targetより非貫通を
優先し、その後Stretch制約を再収束できます。

## Predictive collision

### Collision Backend

- `Bone-Guided OptiX`: 本番経路。BGRPのレイ交差をRT Coreで処理します。
- `Reference CUDA Triangles`: ガイドなし検証用。全三角形走査のため大規模用途向けでは
  ありません。

### Hair Radius / Contact Margin

物理的な接触殻は次です。

```text
clearance = Hair Radius + Contact Margin
C_contact = dot(q - surface, outwardNormal) - clearance >= 0
```

1 cmの予測帯とは別です。Prediction Bandを大きくしても、髪がその距離だけ浮くことは
ありません。

### BGRP Sample Spacing

BGRPのOptiXレイは半径ゼロなので、各粒子辺の両端を含め、この値以下の等間隔で軸を
サンプリングします。小さくすると細い部位や曲率の高いBodyを捕捉しやすくなりますが、
`bone_guided_query_count`が増えます。

### Bone Hysteresis

別ボーンがこの距離以上有利になるまで、サンプルが前回選んだガイドボーンを保持します。
関節付近のガイド切り替え振動を抑えます。

### Prediction Band (既定10 mm)

サブステップ開始時の符号付き分離が

```text
separation <= clearance + Prediction Band
```

のサンプルを予測接触候補にします。BGRPが返した三角形IDと重心座標から、その三角形上の
同じ点をサブステップ終了時へ移動し、まだ採用していない粒子候補へ非貫通制約を掛けます。

### Contact Coupling Passes

Main反復後にBGRPで候補姿勢を再検査し、Stretch、Bend、開始面の予測接触、終了面の
接触を交互に解く回数です。この段階は旧版のcollision-only push-outではありません。
接触の直後にも辺長制約を解くため、貫通を避けながら辺長を戻せます。

### Friction / Restitution

確定位置から速度を再構成した後、ヒット三角形の重心速度に対する内向き法線速度を除去
します。Restitutionは反発、Frictionは接線相対速度の減衰率です。

## Substeps

Adaptive Substepsでは次を見積もります。

```text
hairMotion = max(
    前フレームの実測粒子移動,
    現在速度 × frameDt + 0.5 × |gravity| × frameDt²,
    Pin Target移動)

relativeMotion = hairMotion + max(Body移動, Clothes移動)
motionBudget = min(Max Relative Motion/Substep, 0.5 × Prediction Band)
requested = ceil(relativeMotion / motionBudget)
substeps = clamp(max(Minimum Substeps, requested), Minimum, Maximum)
```

Body/Clothes移動は対応頂点とガイドボーン端点の最大移動量です。HairとBodyが互いに
近づくケースを扱うため、`max`ではなくHairとColliderの移動量を加算します。

Maximum Substepsで要求数を満たせない場合は`substep_clamped = true`になります。この
フレームでは予測帯を飛び越える可能性があるため、非貫通の保証ではなく明示的な警告です。

## Advanced

### Inactive Segment Threshold

Rest Lengthがこの値未満になった辺以降を非アクティブな末尾として扱い、最後の有効粒子へ
畳みます。非アクティブ辺がストランド中間に現れた入力は拒否します。

### Surface Feedback Iterations

BlenderのCurves評価結果とNative粒子位置を合わせる線形フィードバック回数です。最後に
Native側で一度だけStretch/Bend/Contactを再調整します。

### Deterministic Mode

粒子制約は固定色順、Body→Clothesの固定順で実行されます。同一GPU・同一入力では完全一致を
検証しています。

## Diagnostics

- `substep_count`: 実際のサブステップ数。
- `substep_clamped`: 必要数がMaximumを超えた。
- `body_contact_count`, `clothes_contact_count`: そのフレームで接触した一意な辺数。
- `max_penetration`: 最終BGRP再検査で残った最大接触殻違反。
- `max_joint_gap`: 最大Stretch辺長誤差（互換フィールド名）。
- `max_bend_error`: 最大Bend Rest距離誤差。
- `max_tangent_error`: 接触辺軸の法線成分を角度化した値。位置制約そのものではありません。
- `max_collider_vertex_motion`: 1フレームの最大Collider／ガイド移動。
- `max_hair_center_motion`: 互換名。0.1.0では最大粒子移動。
- `bone_guided_query_count`: 実行したBGRPサンプルクエリ総数。
- `nan_inf_count`: 非有限粒子状態数。0でなければBakeを中止します。

## 推奨調整順

1. Prediction Bandを10 mm、Max Relative Motion/Substepを2 mmから開始する。
2. `substep_clamped`が出ないMaximum Substepsを確保する。
3. `max_penetration`と`max_joint_gap`を同時に見る。
4. 貫通が残る場合はSample Spacingを小さくし、次にSubstepを細かくする。
5. 辺長誤差が残る場合はMain IterationsまたはContact Coupling Passesを増やす。
6. 最後にStretch/Bend Stiffness、Friction、Contact Marginを見た目へ合わせる。
