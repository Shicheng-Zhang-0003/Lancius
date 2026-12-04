; 2M2 Math Verification Program
; Tests multiple ALU families with fallback logic
;
; Program flow:
;   1. Load feature vector into R0
;   2. Verify with algebra ALU
;   3. If invalid (N flag), try calculus ALU
;   4. If still invalid, try number_theory ALU
;   5. Store result and halt

LOAD  R0, 0x100        ; Load feature vector
VERIFY R0, algebra     ; Try algebra first
BRANCH 0x02, try_calc  ; If N flag (invalid), try calculus
STORE R0, 0x200        ; Algebra succeeded, store result
JMP   done             ; Done

try_calc:
VERIFY R0, calculus    ; Try calculus
BRANCH 0x02, try_num   ; If invalid, try number theory
STORE R0, 0x201        ; Calculus succeeded
JMP   done

try_num:
VERIFY R0, number_theory  ; Try number theory
STORE R0, 0x202        ; Store result regardless

done:
HALT