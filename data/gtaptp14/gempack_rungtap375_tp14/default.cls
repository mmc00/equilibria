! Closure for Default experiment in MCOMP version (Joe's experiment # 3):
!       Large number monopolistic competition and IRTS
!
!
 Exogenous
! Next are from standard GTAP closure
          pop
          psave pcgdswld
          profitslack incomeslack endwslack
          saveslack govslack tradslack
!
! Given IRTS, the output-augmenting technical change in tradable goods
! (TRAD_COMM) is endogenized (while OSCALE is exogenized)
! 
          ao("cgds",REG)
          af afe ava atr
          to txs tms tx tm
          qo(ENDW_COMM,REG)
!
! END OF STANDARD GTAP CLOSURE
!
! EXTRA FOR IRTS MODEL:
!
! mu is the percentage change in markup and is endogenous for tradable
! goods (TRAD_COMM).  The model equation for mu(.) is invoked only when
! markup_on = 1 (which is the case in this experiment for Japan manufactures) 
!
          mu(ENDW_COMM,REG)
          mu("cgds",REG)
!
! p_scale is the percent change of SCALE parameter and is
! set exogenous (and not shocked) since the SCALE values are
! fixed and read from a parameter file
!
          p_scale
!
! OSCALE is a switch to turn on or off industry level scale economies.
! Given IRTS, OSCALE is EXogenized (while the output-augmenting technical
! change in tradable goods ao(TRAD_COMM,REG) is ENDogenized).
!
          oscale(TRAD_COMM,REG)
!
! CV_RATIO is the conjectural variation/number of firms ratio and is held
! fixed in the experiment.  So the change of CV_RATIO (c_CV_RATIO) is set
! exogenous (and not shocked except in the "competition policy" experiment)
!
          c_CV_RATIO
!
! fix the trade balance
          cgdslack("JAPAN")
          dtbal("ROW")
;
Rest Endogenous ;
