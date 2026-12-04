; 2M2 Multi-Family Fallback Chain
; Tries algebra -> calculus -> number_theory -> logic until a family
; returns a positive verdict (P flag), storing the result at 0x200+.

LOAD   R0, 0x100

VERIFY R0, algebra
BRANCH 0x04, done
STORE  R0, 0x200

VERIFY R0, calculus
BRANCH 0x04, done
STORE  R0, 0x201

VERIFY R0, number_theory
BRANCH 0x04, done
STORE  R0, 0x202

VERIFY R0, logic
STORE  R0, 0x203

done:
HALT
