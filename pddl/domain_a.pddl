;; Sokoban, action model A: one action moves the robot by one cell to the north, south, east or
;; west. STRIPS with types and action costs. The three scenarios share this file: what changes
;; is in the problem (which targets, and whether a target keeps its boxes or removes them).
(define (domain sokoban-a)
  (:requirements :strips :typing :action-costs)
  (:types cell direction)

  (:predicates
    (next ?from ?to - cell ?d - direction)  ; one step from ?from towards ?d leads to ?to
    (robot-at ?c - cell)
    (box-at ?c - cell)       ; any box: they are all alike, so they have no names
    (clear ?c - cell)        ; no box here
    (keeps ?c - cell)        ; a box pushed here stays here
    (removes ?c - cell))     ; a box pushed here goes away: the target of scenario 2

  (:functions
    (total-cost) - number
    (drive-cost) - number
    (push-cost) - number)

  (:action drive
    :parameters (?from ?to - cell ?d - direction)
    :precondition (and (robot-at ?from) (next ?from ?to ?d) (clear ?to))
    :effect (and (not (robot-at ?from)) (robot-at ?to)
                 (increase (total-cost) (drive-cost))))

  (:action push
    :parameters (?from ?at ?to - cell ?d - direction)
    :precondition (and (robot-at ?from) (next ?from ?at ?d) (box-at ?at)
                       (next ?at ?to ?d) (clear ?to) (keeps ?to))
    :effect (and (not (robot-at ?from)) (robot-at ?at)
                 (not (box-at ?at)) (clear ?at)
                 (box-at ?to) (not (clear ?to))
                 (increase (total-cost) (push-cost))))

  (:action push-out
    :parameters (?from ?at ?to - cell ?d - direction)
    :precondition (and (robot-at ?from) (next ?from ?at ?d) (box-at ?at)
                       (next ?at ?to ?d) (removes ?to))
    :effect (and (not (robot-at ?from)) (robot-at ?at)
                 (not (box-at ?at)) (clear ?at)
                 (increase (total-cost) (push-cost)))))
