# สรุปผลการพัฒนาและการทดลอง: Virtual Commissioning, Process Physics & 3D Reconstruction Feasibility

เอกสารนี้รวบรวมผลการออกแบบ พัฒนา และทดสอบเชิงปริมาณทั้งหมดในโมดูล `plc_sim/` เพื่อเชื่อมโยงงาน Vision AI (`Aggregate_Project`) เข้ากับระบบควบคุม **PLC (IEC 61131-3)**, แบบจำลอง **First-Principles Process Physics**, และ **3D Digital Twin SCADA (`Vissointan / webservice`)** ตามมาตรฐาน **Purdue Model (ISA-95)**

---

## 1. สถาปัตยกรรมระบบแบบบูรณาการ (Purdue Model L0–L2)

```text
[L0: Field & Process Physics]
  • Smart Camera AI: YOLO26-seg + Temporal State Machine (Aggregate_Project)
  • Process Physics: Beverloo Granular Flow + FIFO Belt Delay + CoppeliaSim Edu V4.11 (Bullet 2.78)
           │  Modbus TCP (%MW0..%MW9: AI State, Confidence, Heartbeat, Sensors, Load Cell)
           ▼
[L1: Control / PLC (IEC 61131-3)]
  • OpenPLC v3 Runtime (:502) / Local Soft-PLC (:5020) — openplc/batching_plc.st (Scan = 50 ms)
  • Vision-Adaptive Beverloo Feedforward + 5 Safety Interlocks (%QX0.0..%QX0.7, %MW10..%MW19)
           │  Modbus TCP (edge-bridge ADAPTER=modbus, vissointan_modbus_map.yaml)
           ▼
[L2: Supervisory SCADA & 3D Digital Twin]
  • Vissointan (E:\03_Thesis\webservice): React 19 + Three.js (centrale-beton.glb @ 65 FPS)
  • Live Tag Browser & Fault-Injection HMI (plc_sim/hmi_server.py @ :8090)
```

### ผลยืนยันการเชื่อมต่อข้ามระบบ (Integration Verification)
- **Vissointan `edge-bridge` (`ModbusAdapter`):** ทดสอบดึงค่าจาก PLC ผ่าน [vissointan_modbus_map.yaml](../vissointan_modbus_map.yaml) ผ่านครบ **`23/23` tags (`Quality.GOOD`)** ตรงกับ `DEMO_PARTS` ของ `centrale-beton.glb`
- **Modbus TCP Round-Trip Latency:** ค่ามัธยฐาน `p50 = 1.07–1.22 ms` (Soft-PLC) และ `1.93 ms` (ผ่าน Live Tag Browser HMI 28 แท็ก)
- **CoppeliaSim Edu V4.11 Live Closed-Loop:** เชื่อม ZeroMQ Remote API (`:23000`) + Native Lua 60Hz Conveyor รันครบ 1 Batch หิน (`5d81688a`) จบที่ **`497.6 kg`** (คลาดเคลื่อน `-0.48%` จากเป้า `500 kg`), `Contamination = 0.0%`

---

## 2. แบบจำลองคณิตศาสตร์และฟิสิกส์ของกระบวนการ (First-Principles Process Physics)

แทนที่จะใช้ Timer Script วนลูปคงที่ ระบบจำลองฟิสิกส์ใน [process_physics.py](../process_physics.py) คำนวณจากกฎทางฟิสิกส์จริงทุก tick (`dt = 50 ms`):

1. **Beverloo Granular Flow Law** สำหรับอัตราการไหลของวัสดุมวลรวมผ่านปากช่องปล่อยขนาด $D = 0.22\text{ m}$:
   $$\dot{m}_c = C \rho_{b,c} \sqrt{g} \cdot u_{\text{gate}} \cdot (D - k d_{p,c})^{5/2}$$
   - **Gravel** ($\rho_b = 1550\text{ kg/m}^3, d_p = 20\text{ mm}, C = 0.58, k = 1.4$): $\dot{m}_g = 45.65\text{ kg/s}$
   - **Sand** ($\rho_b = 1600\text{ kg/m}^3, d_p = 1.5\text{ mm}, C = 0.58, k = 1.4$): $\dot{m}_s = 64.55\text{ kg/s}$ (ทรายเม็ดเล็กกว่าจึงไหลเร็วกว่าหิน ~41%)
2. **Conveyor Transport Delay & In-Flight Mass (FIFO Belt Segments):**
   - สายพานยาว $L = 4.8\text{ m}$, ความเร็ว $v = 1.6\text{ m/s}$ ($T_{\text{belt}} = 3.0\text{ s}$), เวลาเปิด-ปิดประตูนิวเมติก $t_{\text{stroke}} = 1.0\text{ s}$
   - มวลค้างบนสายพานเชิงทฤษฎีที่ยังตกลง Weigh Hopper หลังสั่งปิดประตู:
     $$\hat{m}_{\text{inf}, c} = \dot{m}_c \left(\frac{L}{v} + \frac{t_{\text{stroke}}}{2}\right)$$
     - Gravel: $\hat{m}_{\text{inf}, g} \approx 160\text{ kg}$ | Sand: $\hat{m}_{\text{inf}, s} \approx 226\text{ kg}$
   - PLC ใช้สัญญาณ `AI_Material_State` จาก YOLO26 เลือกค่าชดเชยล่วงหน้า (Vision-Adaptive Feedforward) พร้อมตั้ง `TON_Belt_Drain = 4.5 s` เพื่อระบายมวลค้างบนสายพานออก 100%

---

## 3. ผลการทดลองควบคุมการชั่งและความปลอดภัย (Closed-Loop Ablation)

รันด้วย [run_experiments.py](../run_experiments.py) (บันทึกตารางดิบไว้ที่ [experiment_summary.csv](experiment_summary.csv)) บนคลิปจริงจาก YOLO26-seg:

### 3.1 เปรียบเทียบกลยุทธ์ควบคุมการชั่งน้ำหนัก (เป้า 500 kg)

| วัสดุ (คลิปจริง YOLO26) | `S0 Naive` (ไม่ชดเชย) | `S1 Fixed` (ค่ากลาง 193 kg) | **`S2 Vision-Adaptive` (ที่เสนอ)** | Contamination |
|---|---:|---:|---:|---:|
| **หิน (`5d81688a`)** | `652.7 kg (+30.54%)` | `459.4 kg (-8.12%)` | **`493.5 kg (-1.30%)`** | **`0.0%`** |
| **ทราย (`0a48349e`)** | `715.1 kg (+43.01%)` | `521.8 kg (+4.36%)` | **`489.6 kg (-2.08%)`** | **`0.0%`** |

**ข้อค้นพบหลัก:**
- หากไม่มีการชดเชย In-Flight (`S0`), มวลบนสายพานทำให้ชั่งเกินเป้าถึง **`+30.5%` ถึง `+43.0%`**
- หากใช้ค่าชดเชยคงที่ค่าเดียว (`S1`), เพราะอัตราการไหลของหินและทรายต่างกันตามกฎ Beverloo ทำให้หินขาด (`-8.12%`) แต่ทรายเกิน (`+4.36%`)
- เมื่อใช้ **`S2 Vision-Adaptive Beverloo Feedforward`** ที่นำผลจำแนกวัสดุจาก YOLO26 มาเลือกจุดตัดชดเชยใน PLC ความคลาดเคลื่อนลดลงเหลือเพียง **`-1.30%` (หิน)** และ **`-2.08%` (ทราย)** พร้อมการปนเปื้อน **`0.0%`**

![Batch Control Comparison](fig01_batch_control_comparison.png)

### 3.2 การตรวจสอบ Safety Interlocks (IEC 61131-3 Scan = 50 ms)

| กรณีทดสอบ | เหตุการณ์ที่ป้อน | Fault Code ที่ PLC ล็อก | เวลาตอบสนอง (Δt) | Contamination | Mutual Exclusion |
|---|---|---|---|---:|---|
| **คลิปจริง `32842c3f`** | หินเปลี่ยนสถานะเป็น `MIXED` | `MIXED_MATERIAL (1)` | ตรวจพบที่ `t = 3.30 s` | `0.0%` | PASS |
| **Mid-Feed `MIXED`** | ฉีด `MIXED` กลางการเท (`t = 3.50 s`) | `MIXED_MATERIAL (1)` | `≤ 50 ms` (1 scan) | `0.0%` | PASS |
| **Vision Watchdog Freeze** | หยุด `AI_Heartbeat` (`t = 3.50 s`) | `VISION_TIMEOUT (3)` | `1.95 s` (ตรงเกณฑ์ `2.0 s`) | `0.0%` | PASS |
| **Hard E-Stop** | ตัดวงจร NC E-Stop (`t = 4.00 s`) | `ESTOP_ACTIVE (5)` | `50 ms` (1 scan) | `0.0%` | PASS |

![Safety Interlock Verification](fig02_safety_interlocks.png)

---

## 4. การศึกษาความเป็นไปได้เสริม: 3D Reconstruction จากวิดีโอด้วย LingBot-Map 2.0 (Colab T4)

ทดลองนำโมเดล **LingBot-Map 2.0 (`Robbyant/lingbot-map-v2`)** มารันผ่าน WSL `colab` CLI บน **NVIDIA Tesla T4 (`sm_75`, 15.3 GB VRAM, PyTorch 2.14.1+cu130)** เพื่อประเมินว่าสามารถสร้างโมเดล 3D ของสถานที่/โรงงานจากวิดีโอ RGB แทนไฟล์ CAD ได้หรือไม่

### 4.1 ปัญหาทางเทคนิคที่พบและวิธีแก้ไข
- **ข้อจำกัด Colab CLI L4:** `POST /tun/m/assign` สำหรับ L4/A100/G4 ติด HTTP 503 ที่ Google Edge Proxy ~30s (Issue #282 / #398) — บันทึกวิธีแก้ไว้ใน [colab_l4_public_api.py](../colab_l4_public_api.py) (Public API `v1beta/runtimes`) และ [colab_lingbot_map2_l4.ipynb](../colab_lingbot_map2_l4.ipynb)
- **Bug ของ FlashInfer บน T4 (`sm_75`):** โค้ดเดิมใน `flashinfer_cache.py` เรียก `BatchPrefillWithPagedKVCacheWrapper(backend="fa2")` ซึ่งต้องการ Ampere `sm_80+` ทำให้แครช `CUDA error: unspecified launch failure` ที่เฟรมที่ 9
- **การแก้ไข ([t4_run_40f_crisp.py](../t4_run_40f_crisp.py)):** เพิ่ม fallback ใช้ PyTorch native `F.scaled_dot_product_attention` ใน `torch.float16` เมื่อ `compute_capability < (8, 0)` → ปลดล็อกให้ **Tesla T4 รันสตรีมต่อเนื่อง 40 เฟรมได้สำเร็จใน ~97 วินาที (`0.41 fps`) โดยไม่แครช**

### 4.2 ผลการทดสอบเชิงปริมาณ (เปรียบเทียบ 3 ชุดข้อมูล)

| ชุดข้อมูล | จำนวนเฟรม | เวลา (T4) | เกณฑ์กรอง | เฟรมที่ผ่านเกณฑ์ | จุด 3D ที่ได้ | ขนาด `.glb` | ข้อสังเกตคุณภาพ |
|---|---:|---:|---|---:|---:|---:|---|
| **คลิปหินจริง `5d81688a.mp4`** (กล้องติดตายตัว) | 8 | — | `conf ≥ P25` | 8 / 8 | `221,184` | `3.54 MB` | Depth แยกกองหิน-กระบะดัมพ์คม แต่เป็นเปลือก 2.5D ด้านหน้า (ไม่มี parallax) |
| **ตัวอย่างห้องพัก `apartment`** (กล้องเดินคมๆ แนวนอน) | 40 | `97.4 s` | `conf ≥ 1.5` + edge filter | **39 / 40** | **`1,217,664`** *(สุ่มเก็บ 400k)* | `6.40 MB` | ผนัง 90° คม ชัด เห็นแปลนห้องและเส้นทางกล้องต่อเนื่อง |
| **ตึก 3 ชั้น `cab_3floor_hero_tour.mp4`** (เรนเดอร์ gsplat เบลอ แนวตั้ง) | 40 | `96.5 s` | `conf ≥ 1.5` + edge filter | **11 / 40** | **`45,945`** *(น้อยกว่า 26 เท่า)* | `0.74 MB` | ภาพเบลอและมีแถบ overlay กวน pose ทำให้ 29 เฟรมความมั่นใจตกต่ำกว่า 1.5 |

| คลิปหิน `5d81688a.mp4` | ห้องพัก `apartment` (40 เฟรม) | ตึก 3 ชั้น `cab_3floor` (40 เฟรม) |
|---|---|---|
| ![5d81688a](lingbot_preview.png) | ![apartment 40f](lingbot_apartment_40f_preview.png) | ![cab_3floor 40f](lingbot_cab_3floor_40f_preview.png) |

### 4.3 บทสรุปเชิงวิศวกรรม (Engineering Verdict)
1. **LingBot-Map 2.0 ไม่เหมาะแทน CAD สำหรับ Digital Twin โรงงาน:** ตัวโมเดลทำนาย Depth ที่ความละเอียด `288 × 512` (ออกแบบมาสำหรับ Robot SLAM / Pose Tracking แบบเรียลไทม์) ผลลัพธ์เป็น Point Cloud หยาบแบบ relative scale ไม่คมพอจะเห็นรายละเอียดวัตถุ/เครื่องจักรเหมือน CAD หรือ 3D Gaussian Splatting 4K
2. **การเลือกสถาปัตยกรรมที่ถูกต้องสำหรับวิทยานิพนธ์:**
   - **Digital Twin หลัก:** ใช้โมเดล SketchUp CAD **`centrale-beton.glb`** บน **Vissointan (`E:\03_Thesis\webservice`)** ที่ 65 FPS ซึ่งคมชัดและแยกชิ้นส่วนเครื่องจักรผูกกับ Modbus Tag ได้จริง (`23/23` tags)
   - **LingBot-Map 2.0:** รายงานเป็น **Feasibility / Ablation Study** ที่พิสูจน์ข้อจำกัดด้านความละเอียด (`288×512`), ผลกระทบของความคมชัดของวิดีโอต่อ confidence (`1.22M` vs `45.9k` points), และศักยภาพในการต่อยอดวัดความลึก/ปริมาตรกองหินจากกล้อง RGB
