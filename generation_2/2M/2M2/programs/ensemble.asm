; 2M2 Ensemble Program
; Runs all 8 clones of the algebra ALU and uses the median verdict.
; This exercises the full 8-clone ensemble path (8 ALU executions, ~3s).

LOAD      R0, 0x100
VERIFYALL R0, algebra
HALT
