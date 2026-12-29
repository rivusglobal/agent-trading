"""Field ingestion jobs: producers into the field store.

Each job fetches from one vendor (or derives from bars), writes sparse
availability-stamped observations into the
:class:`~rivus.core.market_data.fields.field.store.FieldStore`,
registers its :class:`~rivus.core.market_data.catalog.field_definition.FieldDefinition`s, and
writes :class:`~rivus.core.market_data.catalog.field_client_availability.FieldClientAvailability`
rows back into the field catalog. Jobs are the point-in-time authority: they
stamp every observation with AVAILABILITY time (publish/filing), never
fiscal-period/effective time.

The vendor HTTP layer is isolated behind the
:class:`~rivus.core.market_data.fields.ingestion.vendor_client.FieldVendorClient`
protocol so every job is fully contract-testable against synthetic fixture
payloads. The real HTTP clients raise
:class:`~rivus.core.market_data.fields.ingestion.vendor_client.CredentialsNotConfiguredError`
when their credential env var is absent — jobs fail loudly, never silently skip.
"""

from __future__ import annotations
