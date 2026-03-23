;; UAV Low-Altitude Multi-Agent Delivery Domain with Minimal Shared Resource
;; Simplified evaluation variant: removes altitude-control detours while
;; preserving shared-sector coordination. STRIPS-compatible for pyperplan.

(define (domain uav-lowalt-shared)
  (:requirements :strips :typing)

  (:types
    uav package location weather sector - object
  )

  (:predicates
    (at ?u - uav ?l - location)
    (carrying ?u - uav ?p - package)
    (empty_hands ?u - uav)
    (battery_ok ?u - uav)
    (connected ?l1 - location ?l2 - location)
    (weather_at ?l - location ?w - weather)
    (flyable_weather ?w - weather)
    (pkg_at ?p - package ?l - location)
    (pkg_destination ?p - package ?l - location)
    (pkg_delivered ?p - package)
    (in_sector ?l - location ?s - sector)
    (sector_available ?s - sector)
  )

  (:action fly
    :parameters (?u - uav ?from - location ?to - location ?w - weather ?s_from - sector ?s_to - sector)
    :precondition (and
      (at ?u ?from)
      (connected ?from ?to)
      (weather_at ?to ?w)
      (flyable_weather ?w)
      (battery_ok ?u)
      (in_sector ?from ?s_from)
      (in_sector ?to ?s_to)
      (sector_available ?s_to)
    )
    :effect (and
      (not (at ?u ?from))
      (at ?u ?to)
      (sector_available ?s_from)
      (not (sector_available ?s_to))
    )
  )

  (:action pickup
    :parameters (?u - uav ?p - package ?l - location)
    :precondition (and
      (at ?u ?l)
      (pkg_at ?p ?l)
      (empty_hands ?u)
    )
    :effect (and
      (carrying ?u ?p)
      (not (empty_hands ?u))
      (not (pkg_at ?p ?l))
    )
  )

  (:action deliver
    :parameters (?u - uav ?p - package ?l - location)
    :precondition (and
      (at ?u ?l)
      (carrying ?u ?p)
      (pkg_destination ?p ?l)
    )
    :effect (and
      (not (carrying ?u ?p))
      (empty_hands ?u)
      (pkg_delivered ?p)
    )
  )
)
