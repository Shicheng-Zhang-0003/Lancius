; 2M2 Test Program — Qwen-as-CU / Lancius-as-ALU
; 
; This program demonstrates the FDE cycle:
; 1. Load a feature vector into R0
; 2. Verify it with the algebra ALU
; 3. Branch based on verdict
; 4. Halt

; Load feature vector from address 0x100 into R0
LOAD  R0, 0x100

; Verify with algebra ALU (family index 0)
VERIFY R0, algebra

; If verdict is invalid (N flag), branch to retry
BRANCH 0x02, retry  ; N flag = 0x02

; Verdict is valid, store result
STORE R0, 0x200
HALT

retry:
; Try with calculus ALU instead
VERIFY R0, calculus
STORE R0, 0x201
HALT

; Data section (feature vectors)
; Address 0x100: a sample 65-dim feature vector (all zeros for testing)
; In real use, this would be populated by the bridge/feature extractor