import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ApiError, createApiClient } from "@/lib/http/client";

const client = createApiClient({ getBaseUrl: () => "", fetchImpl: globalThis.fetch });

export interface LocalPricing {
  provider: string;
  model: string;
  revision: string;
  source: "bundled" | "official" | "manual" | "missing";
  updated: number;
  failed: boolean;
  can_reset: boolean;
  per_million: (number | null)[];
}

export type GroupPricing = LocalPricing | { quotes: LocalPricing[] };

export function pricingRows(pricing: GroupPricing) {
  return "quotes" in pricing ? pricing.quotes : [pricing];
}

interface Props {
  pricing: LocalPricing;
  manualRoute: boolean;
  canEdit: boolean;
  refresh: () => Promise<void>;
}

export function ModelPricing({ pricing, manualRoute, canEdit, refresh }: Props) {
  const { t } = useTranslation();
  const initial = pricing.per_million.map((value) => value?.toString() ?? "");
  const [values, setValues] = useState(initial);
  const [editing, setEditing] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const valid = values.every((value) => /^[0-9]{1,9}(\.[0-9]{1,9})?$/.test(value));
  const fields = [t("aiHub.rates.input"), t("aiHub.rates.cached"), t("aiHub.rates.output")];
  const tiers = [t("aiHub.rates.standard"), t("aiHub.rates.long")];

  function cancelEdit() {
    setEditing(false);
    setValues(initial);
    setError("");
  }

  async function save(reset: boolean) {
    setBusy(true);
    setError("");
    try {
      await client.request("POST", "/local/subscriptions/pricing", {
        headers: { "X-Gateway-View": "dashboard" },
        body: {
          provider: pricing.provider,
          model: pricing.model,
          revision: pricing.revision,
          per_million: reset ? null : values.map(Number),
        },
        redirect: "error",
      });
      await refresh();
      setEditing(false);
    } catch (err) {
      setError(err instanceof ApiError && err.status === 409 ? t("aiHub.rates.conflict") : t("aiHub.rates.error"));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section aria-label={t("aiHub.rates.title")} className="mt-4 space-y-3 rounded-lg border p-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h4 className="font-medium">{t("aiHub.rates.title")}</h4>
        <span className="text-sm text-muted-foreground">{t(`aiHub.rates.${pricing.source}`)}</span>
      </div>
      <p className="text-sm text-muted-foreground">
        <span className="block break-all font-medium text-foreground">
          {pricing.provider}/{pricing.model}
        </span>
        {manualRoute ? t("aiHub.rates.api") : t("aiHub.rates.subscription")}
      </p>
      {tiers.map((tier, row) => (
        <div key={tier}>
          <p className="mb-1 text-sm font-medium">{tier}</p>
          <div className="grid grid-cols-3 gap-2">
            {fields.map((field, column) => {
              const index = row * 3 + column;
              const rate = pricing.per_million[index];
              return (
                <label key={field} className="min-w-0 text-sm">
                  <span className="text-muted-foreground">{field}</span>
                  {editing ? (
                    <Input
                      type="text"
                      inputMode="decimal"
                      aria-label={tier + " " + field}
                      value={values[index]}
                      disabled={busy}
                      onChange={(event) => setValues(values.map((v, i) => (i === index ? event.target.value : v)))}
                    />
                  ) : (
                    <span className="block break-all tabular-nums">
                      {rate == null ? t("aiHub.rates.missing") : "$" + rate}
                    </span>
                  )}
                </label>
              );
            })}
          </div>
        </div>
      ))}
      {pricing.updated > 0 && (
        <p className="text-xs text-muted-foreground">
          {t("aiHub.rates.updated", { time: new Date(pricing.updated * 1000).toLocaleString() })}
        </p>
      )}
      {pricing.failed && (
        <p role="status" className="text-sm">
          {pricing.updated ? t("aiHub.rates.failed") : t("aiHub.rates.unavailable")}
        </p>
      )}
      {editing && (
        <p className="text-sm">{t("aiHub.rates.shared", { provider: pricing.provider, model: pricing.model })}</p>
      )}
      {editing && !valid && (
        <p role="alert" className="text-sm text-destructive">
          {t("aiHub.rates.invalid")}
        </p>
      )}
      {error && (
        <p role="alert" className="text-sm text-destructive">
          {error}
        </p>
      )}
      {canEdit && (
        <div className="flex flex-wrap gap-2">
          {editing ? (
            <>
              <Button type="button" disabled={busy || !valid} onClick={() => void save(false)}>
                {t("aiHub.rates.save")}
              </Button>
              <Button type="button" variant="outline" disabled={busy} onClick={cancelEdit}>
                {t("aiHub.rates.cancel")}
              </Button>
            </>
          ) : (
            <>
              <Button type="button" variant="outline" disabled={busy} onClick={() => setEditing(true)}>
                {t("aiHub.rates.edit")}
              </Button>
              {pricing.source === "manual" && pricing.can_reset && (
                <Button type="button" variant="outline" disabled={busy} onClick={() => void save(true)}>
                  {t("aiHub.rates.reset")}
                </Button>
              )}
            </>
          )}
        </div>
      )}
    </section>
  );
}
