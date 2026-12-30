(* ============================================================================
 * Aggregate Batching Plant Virtual Commissioning PLC Program (IEC 61131-3 ST)
 * Compatible with OpenPLC Editor & OpenPLC v3 Runtime (Modbus TCP Port 502)
 *
 * I/O Mapping (OpenPLC v3 Modbus TCP):
 *   Coils 0..7              <-> %QX0.0..%QX0.7  (Actuator Commands & Lamps)
 *   Holding Regs 1024..1033 <-> %MW0..%MW9      (Vision AI + Plant Sensors)
 *   Holding Regs 1034..1043 <-> %MW10..%MW19    (PLC Telemetry & Fault Status)
 *
 * Safety Interlocks Implemented:
 *   1. Hard E-Stop (NC logic: bit 6 of %MW3 must be 1 to run)
 *   2. Mutual Exclusion: CMD_Gravel_Gate and CMD_Sand_Gate can NEVER be TRUE together
 *   3. Vision Stability Timer (TON 1500 ms) before opening any bin gate
 *   4. Fail-Safe Latch on MIXED (3) or AMBIGUOUS (4) material detection
 *   5. Vision Watchdog Timer (2000 ms) on AI_Heartbeat (%MW2)
 *   6. In-Flight Material Cutoff Compensation (closes gate at Target - InFlight_kg)
 * ============================================================================ *)

PROGRAM AggregateBatchingPLC
  VAR
    (* Digital Outputs mapped to Modbus Coils 0..7 *)
    CMD_Gravel_Gate    AT %QX0.0 : BOOL := FALSE;
    CMD_Sand_Gate      AT %QX0.1 : BOOL := FALSE;
    CMD_Feeder_Belt    AT %QX0.2 : BOOL := FALSE;
    CMD_Collector_Belt AT %QX0.3 : BOOL := FALSE;
    CMD_Skip_Hoist     AT %QX0.4 : BOOL := FALSE;
    CMD_Mixer          AT %QX0.5 : BOOL := FALSE;
    LAMP_Green_Run     AT %QX0.6 : BOOL := FALSE;
    LAMP_Red_Alarm     AT %QX0.7 : BOOL := FALSE;

    (* Inputs written over Modbus TCP into %MW0..%MW9 (HR 1024..1033) *)
    AI_Material_State  AT %MW0   : UINT := 0;    (* 0=NONE, 1=GRAVEL, 2=SAND, 3=MIXED, 4=AMBIG *)
    AI_Confidence      AT %MW1   : UINT := 0;    (* 0..1000 *)
    AI_Heartbeat       AT %MW2   : UINT := 0;    (* Rolling counter *)
    Plant_Sensor_Word  AT %MW3   : UINT := 64;   (* Bit6=1 => E-Stop healthy *)
    Weigh_Hopper_Kg    AT %MW4   : UINT := 0;    (* Load cell kg *)
    Bin1_Gravel_Pct    AT %MW5   : UINT := 800;  (* 80.0% *)
    Bin2_Sand_Pct      AT %MW6   : UINT := 800;  (* 80.0% *)
    Mixer_Current_x10  AT %MW7   : UINT := 0;
    Contamination_x10  AT %MW8   : UINT := 0;
    HMI_Cmd_Word       AT %MW9   : UINT := 1;    (* Bit0=AutoEnable, Bit1=FaultReset *)

    (* PLC Status & Telemetry Outputs in %MW10..%MW19 (HR 1034..1043) *)
    PLC_Fault_Code     AT %MW10  : UINT := 0;
    PLC_Step           AT %MW11  : UINT := 0;
    PLC_Stable_Ms      AT %MW12  : UINT := 0;
    PLC_Batch_Count    AT %MW13  : UINT := 0;
    PLC_Target_Kg      AT %MW14  : UINT := 500;
    PLC_Inflight_G_Kg  AT %MW15  : UINT := 160;  (* Beverloo Gravel: 45.65 kg/s * 3.5 s *)
    PLC_Active_Mat     AT %MW16  : UINT := 0;
    PLC_Scan_Counter   AT %MW17  : UINT := 0;
    PLC_Inflight_S_Kg  AT %MW18  : UINT := 226;  (* Beverloo Sand:   64.55 kg/s * 3.5 s *)
    PLC_Control_Mode   AT %MW19  : UINT := 2;    (* 0=Naive, 1=Fixed(193kg), 2=VisionAdaptive *)
    Active_Inflight_Kg : UINT := 160;

    (* Internal unpacked flags *)
    SNS_Truck_Present  : BOOL := FALSE;
    LS_Gravel_Open     : BOOL := FALSE;
    LS_Sand_Open       : BOOL := FALSE;
    SNS_Gravel_Full    : BOOL := FALSE;
    SNS_Sand_Full      : BOOL := FALSE;
    SNS_Overload       : BOOL := FALSE;
    ESTOP_OK           : BOOL := TRUE;
    HMI_Auto_Enable    : BOOL := TRUE;
    HMI_Fault_Reset    : BOOL := FALSE;

    (* Internal timers & state *)
    Prev_Heartbeat     : UINT := 0;
    Prev_Candidate_Mat : UINT := 0;
    TON_Stable         : TON;
    TON_Watchdog       : TON;
    TON_Belt_Drain     : TON;
    TON_Batch_Hold     : TON;
    Cutoff_Kg          : UINT := 455;
    Fault_Latched      : BOOL := FALSE;
  END_VAR

  (* 1. Increment scan heartbeat & compute Vision-Adaptive In-Flight Cutoff *)
  PLC_Scan_Counter := PLC_Scan_Counter + 1;
  IF PLC_Target_Kg = 0 THEN
    PLC_Target_Kg := 500;
  END_IF;
  IF PLC_Control_Mode = 0 THEN
    Active_Inflight_Kg := 0; (* S0 Naive: no in-flight compensation *)
  ELSIF PLC_Control_Mode = 1 THEN
    Active_Inflight_Kg := (PLC_Inflight_G_Kg + PLC_Inflight_S_Kg) / 2; (* S1 Fixed mean *)
  ELSE
    (* S2 Vision-Adaptive Beverloo Feedforward *)
    IF PLC_Active_Mat = 2 THEN
      Active_Inflight_Kg := PLC_Inflight_S_Kg;
    ELSE
      Active_Inflight_Kg := PLC_Inflight_G_Kg;
    END_IF;
  END_IF;
  IF PLC_Target_Kg > Active_Inflight_Kg THEN
    Cutoff_Kg := PLC_Target_Kg - Active_Inflight_Kg;
  ELSE
    Cutoff_Kg := PLC_Target_Kg;
  END_IF;

  (* 2. Unpack bitfields from %MW3 and %MW9 *)
  SNS_Truck_Present := (Plant_Sensor_Word AND 16#0001) <> 0;
  LS_Gravel_Open    := (Plant_Sensor_Word AND 16#0002) <> 0;
  LS_Sand_Open      := (Plant_Sensor_Word AND 16#0004) <> 0;
  SNS_Gravel_Full   := (Plant_Sensor_Word AND 16#0008) <> 0;
  SNS_Sand_Full     := (Plant_Sensor_Word AND 16#0010) <> 0;
  SNS_Overload      := (Plant_Sensor_Word AND 16#0020) <> 0;
  ESTOP_OK          := (Plant_Sensor_Word AND 16#0040) <> 0;

  HMI_Auto_Enable   := (HMI_Cmd_Word AND 16#0001) <> 0;
  HMI_Fault_Reset   := (HMI_Cmd_Word AND 16#0002) <> 0;

  (* 3. Vision Watchdog: triggers if AI_Heartbeat stalls for 2.0 s while Auto & Truck active *)
  TON_Watchdog(
    IN := HMI_Auto_Enable AND SNS_Truck_Present AND (AI_Heartbeat = Prev_Heartbeat),
    PT := T#2000ms
  );
  Prev_Heartbeat := AI_Heartbeat;

  (* 4. Safety & Fault Evaluation (Priority Order) *)
  IF NOT ESTOP_OK THEN
    Fault_Latched  := TRUE;
    PLC_Fault_Code := 5; (* ESTOP_ACTIVE *)
  ELSIF SNS_Overload THEN
    Fault_Latched  := TRUE;
    PLC_Fault_Code := 7; (* MOTOR_OVERLOAD *)
  ELSIF TON_Watchdog.Q THEN
    Fault_Latched  := TRUE;
    PLC_Fault_Code := 3; (* VISION_TIMEOUT *)
  ELSIF SNS_Truck_Present AND (AI_Material_State = 3) THEN
    Fault_Latched  := TRUE;
    PLC_Fault_Code := 1; (* MIXED_MATERIAL *)
  ELSIF SNS_Truck_Present AND (AI_Material_State = 4) THEN
    Fault_Latched  := TRUE;
    PLC_Fault_Code := 2; (* AMBIGUOUS_VISION *)
  ELSIF (AI_Material_State = 1 AND SNS_Gravel_Full) OR (AI_Material_State = 2 AND SNS_Sand_Full) THEN
    Fault_Latched  := TRUE;
    PLC_Fault_Code := 4; (* SILO_FULL *)
  END_IF;

  (* Fault Reset by Operator *)
  IF Fault_Latched AND HMI_Fault_Reset AND ESTOP_OK AND NOT SNS_Overload THEN
    Fault_Latched  := FALSE;
    PLC_Fault_Code := 0;
    PLC_Step       := 0;
    PLC_Active_Mat := 0;
  END_IF;

  (* 5. Vision Stability Timer (1.5 s continuous Gravel or Sand detection) *)
  IF (NOT Fault_Latched) AND HMI_Auto_Enable AND SNS_Truck_Present
     AND ((AI_Material_State = 1) OR (AI_Material_State = 2))
     AND (AI_Material_State = Prev_Candidate_Mat) THEN
    TON_Stable(IN := TRUE, PT := T#1500ms);
  ELSE
    TON_Stable(IN := FALSE, PT := T#1500ms);
  END_IF;
  Prev_Candidate_Mat := AI_Material_State;
  PLC_Stable_Ms := TIME_TO_UINT(TON_Stable.ET);

  (* 6. Main Finite State Machine *)
  IF Fault_Latched OR (NOT HMI_Auto_Enable) THEN
    CMD_Gravel_Gate    := FALSE;
    CMD_Sand_Gate      := FALSE;
    CMD_Feeder_Belt    := FALSE;
    CMD_Collector_Belt := FALSE;
    CMD_Skip_Hoist     := FALSE;
    CMD_Mixer          := FALSE;
    LAMP_Green_Run     := FALSE;
    LAMP_Red_Alarm     := Fault_Latched;
    IF Fault_Latched THEN
      PLC_Step := 9; (* FAULT_LOCKED *)
    ELSE
      PLC_Step := 0; (* IDLE *)
    END_IF;
    TON_Belt_Drain(IN := FALSE, PT := T#4500ms);
    TON_Batch_Hold(IN := FALSE, PT := T#2000ms);

  ELSE
    LAMP_Red_Alarm := FALSE;
    LAMP_Green_Run := TRUE;

    CASE PLC_Step OF
      0: (* IDLE *)
        CMD_Gravel_Gate    := FALSE;
        CMD_Sand_Gate      := FALSE;
        CMD_Feeder_Belt    := FALSE;
        CMD_Collector_Belt := FALSE;
        CMD_Skip_Hoist     := FALSE;
        CMD_Mixer          := FALSE;
        PLC_Active_Mat     := 0;
        IF SNS_Truck_Present THEN
          PLC_Step := 1;
        END_IF;

      1: (* DETECTING: wait for stable Vision state *)
        CMD_Gravel_Gate    := FALSE;
        CMD_Sand_Gate      := FALSE;
        CMD_Feeder_Belt    := FALSE;
        CMD_Collector_Belt := FALSE;
        IF NOT SNS_Truck_Present THEN
          PLC_Step := 0;
        ELSIF TON_Stable.Q THEN
          PLC_Active_Mat := AI_Material_State;
          PLC_Step := 2;
        END_IF;

      2: (* OPENING_GATE: command selected gate and wait for Limit Switch *)
        CMD_Gravel_Gate    := (PLC_Active_Mat = 1);
        CMD_Sand_Gate      := (PLC_Active_Mat = 2);
        CMD_Feeder_Belt    := FALSE;
        CMD_Collector_Belt := TRUE; (* pre-start collector belt *)
        IF (PLC_Active_Mat = 1 AND LS_Gravel_Open) OR (PLC_Active_Mat = 2 AND LS_Sand_Open) THEN
          PLC_Step := 3;
        END_IF;

      3: (* FEEDING: run belts until Weigh_Hopper reaches Cutoff_Kg (in-flight compensation) *)
        CMD_Gravel_Gate    := (PLC_Active_Mat = 1);
        CMD_Sand_Gate      := (PLC_Active_Mat = 2);
        CMD_Feeder_Belt    := TRUE;
        CMD_Collector_Belt := TRUE;
        IF Weigh_Hopper_Kg >= Cutoff_Kg THEN
          CMD_Gravel_Gate := FALSE;
          CMD_Sand_Gate   := FALSE;
          PLC_Step := 4;
        END_IF;

      4: (* DRAINING_BELT: keep belts running 4.5 s to clear 100% of in-flight aggregate *)
        CMD_Gravel_Gate    := FALSE;
        CMD_Sand_Gate      := FALSE;
        CMD_Feeder_Belt    := TRUE;
        CMD_Collector_Belt := TRUE;
        TON_Belt_Drain(IN := TRUE, PT := T#4500ms);
        IF TON_Belt_Drain.Q THEN
          TON_Belt_Drain(IN := FALSE, PT := T#4500ms);
          PLC_Batch_Count := PLC_Batch_Count + 1;
          PLC_Step := 5;
        END_IF;

      5: (* BATCH_COMPLETE: run Skip Hoist & Mixer briefly then return to IDLE *)
        CMD_Gravel_Gate    := FALSE;
        CMD_Sand_Gate      := FALSE;
        CMD_Feeder_Belt    := FALSE;
        CMD_Collector_Belt := FALSE;
        CMD_Skip_Hoist     := TRUE;
        CMD_Mixer          := TRUE;
        TON_Batch_Hold(IN := TRUE, PT := T#2000ms);
        IF TON_Batch_Hold.Q THEN
          TON_Batch_Hold(IN := FALSE, PT := T#2000ms);
          CMD_Skip_Hoist := FALSE;
          CMD_Mixer      := FALSE;
          PLC_Step := 0;
        END_IF;
    END_CASE;
  END_IF;

  (* 7. Hard Mutual Exclusion Guard (Final Output Interlock) *)
  IF CMD_Gravel_Gate AND CMD_Sand_Gate THEN
    CMD_Gravel_Gate := FALSE;
    CMD_Sand_Gate   := FALSE;
    Fault_Latched   := TRUE;
    PLC_Fault_Code  := 6; (* INTERLOCK_CONFLICT *)
    LAMP_Red_Alarm  := TRUE;
    LAMP_Green_Run  := FALSE;
  END_IF;
END_PROGRAM

CONFIGURATION Config0
  RESOURCE Res0 ON PLC
    TASK MainTask(INTERVAL := T#50ms, PRIORITY := 0);
    PROGRAM Inst0 WITH MainTask : AggregateBatchingPLC;
  END_RESOURCE
END_CONFIGURATION
