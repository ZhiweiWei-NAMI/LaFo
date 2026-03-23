;; UAV Low-Altitude Multi-Agent Delivery Domain (Schema Version v2)
;; Minimal schema change over the simplified base domain: pickup and deliver
;; additionally require the current location weather to be flyable.

(define (domain uav-lowalt)
  (:requirements :strips :typing)

  (:types
    uav package location weather - object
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
  )

  (:action fly
    :parameters (?u - uav ?from - location ?to - location ?w - weather)
    :precondition (and
      (at ?u ?from)
      (connected ?from ?to)
      (weather_at ?to ?w)
      (flyable_weather ?w)
      (battery_ok ?u)
    )
    :effect (and
      (not (at ?u ?from))
      (at ?u ?to)
    )
  )

  (:action pickup
    :parameters (?u - uav ?p - package ?l - location ?w - weather)
    :precondition (and
      (at ?u ?l)
      (weather_at ?l ?w)
      (flyable_weather ?w)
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
    :parameters (?u - uav ?p - package ?l - location ?w - weather)
    :precondition (and
      (at ?u ?l)
      (weather_at ?l ?w)
      (flyable_weather ?w)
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
