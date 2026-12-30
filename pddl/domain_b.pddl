;; Sokoban, action model B: the robot has a heading. It goes forward by one cell, pushing the box
;; that is there if any, or it turns in place. Each action is one call to a low-level policy:
;; drive, push or turn. STRIPS with types and action costs, one file for the three scenarios.
(define (domain sokoban-b)
  (:requirements :strips :typing :action-costs)
  (:types cell direction)

  (:predicates
    (next ?from ?to - cell ?d - direction)  ; one step from ?from towards ?d leads to ?to
    (left ?d ?l - direction)                ; from ?d, a quarter turn to the left leads to ?l
    (robot-at ?c - cell)
    (facing ?d - direction)
    (box-at ?c - cell)       ; any box: they are all alike, so they have no names
    (clear ?c - cell)        ; no box here
    (keeps ?c - cell)        ; a box pushed here stays here
    (removes ?c - cell))     ; a box pushed here goes away: the target of scenario 2

  (:functions
    (total-cost) - number
    (drive-cost) - number
    (push-cost) - number
    (turn-cost) - number)

  (:action turn_left_90
    :parameters (?d ?l - direction)
    :precondition (and (facing ?d) (left ?d ?l))
    :effect (and (not (facing ?d)) (facing ?l)
                 (increase (total-cost) (turn-cost))))

  (:action turn_right_90
    :parameters (?d ?r - direction)
    :precondition (and (facing ?d) (left ?r ?d))
    :effect (and (not (facing ?d)) (facing ?r)
                 (increase (total-cost) (turn-cost))))

  (:action f-drive
    :parameters (?from ?to - cell ?d - direction)
    :precondition (and (robot-at ?from) (facing ?d) (next ?from ?to ?d) (clear ?to))
    :effect (and (not (robot-at ?from)) (robot-at ?to)
                 (increase (total-cost) (drive-cost))))

  (:action f-push
    :parameters (?from ?at ?to - cell ?d - direction)
    :precondition (and (robot-at ?from) (facing ?d) (next ?from ?at ?d) (box-at ?at)
                       (next ?at ?to ?d) (clear ?to) (keeps ?to))
    :effect (and (not (robot-at ?from)) (robot-at ?at)
                 (not (box-at ?at)) (clear ?at)
                 (box-at ?to) (not (clear ?to))
                 (increase (total-cost) (push-cost))))

  (:action f-push-out
    :parameters (?from ?at ?to - cell ?d - direction)
    :precondition (and (robot-at ?from) (facing ?d) (next ?from ?at ?d) (box-at ?at)
                       (next ?at ?to ?d) (removes ?to))
    :effect (and (not (robot-at ?from)) (robot-at ?at)
                 (not (box-at ?at)) (clear ?at)
                 (increase (total-cost) (push-cost)))))
