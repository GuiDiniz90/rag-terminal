# Data Platform Handbook - Northwind Lanterns (fictional company)

## Refresh schedule

The sales semantic model refreshes every day at 05:30 UTC. If the refresh fails, it retries twice before opening a ticket for the data team.

## Access requests

Access to dashboards is requested through the service desk. Requests for dashboards with salary information also need approval from the finance director.

## Naming conventions

Fact tables use the prefix fct_ and dimension tables use the prefix dim_. Measures are written in title case, for example Net Revenue.
