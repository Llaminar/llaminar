#!/usr/bin/env bash
# @file setup_azure_amx_oidc_credential.sh
# @brief Create a least-privilege Azure Entra App + GitHub OIDC credential scoped to the AMX Spot CI resource group.
#
# Run once with an Azure identity that has Entra Application creation rights and
# Subscription Owner / User Access Administrator rights (a plain Subscription
# Contributor SP cannot create Entra apps or assign RBAC roles).
#
# Usage:
#   scripts/ci/setup_azure_amx_oidc_credential.sh \
#       --subscription-id <SUB_ID> \
#       --repository Llaminar/llaminar \
#       [--resource-group rg-llaminar-amx-ci-eastus2] \
#       [--location eastus2] \
#       [--app-name llaminar-amx-ci-spot] \
#       [--configure-github]
set -euo pipefail

SUBSCRIPTION_ID=""
REPOSITORY="Llaminar/llaminar"
RESOURCE_GROUP="rg-llaminar-amx-ci-eastus2"
LOCATION="eastus2"
APP_NAME="llaminar-amx-ci-spot"
CONFIGURE_GITHUB=false

while (($#)); do
    case "$1" in
        --subscription-id) SUBSCRIPTION_ID="$2"; shift 2 ;;
        --repository) REPOSITORY="$2"; shift 2 ;;
        --resource-group) RESOURCE_GROUP="$2"; shift 2 ;;
        --location) LOCATION="$2"; shift 2 ;;
        --app-name) APP_NAME="$2"; shift 2 ;;
        --configure-github) CONFIGURE_GITHUB=true; shift ;;
        -h|--help)
            sed -n '2,18p' "$0"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${SUBSCRIPTION_ID}" ]]; then
    SUBSCRIPTION_ID="$(az account show --query id -o tsv)"
fi
TENANT_ID="$(az account show --query tenantId -o tsv)"

echo "==> Ensuring dedicated resource group ${RESOURCE_GROUP} in ${LOCATION}"
az group create \
    --subscription "${SUBSCRIPTION_ID}" \
    --name "${RESOURCE_GROUP}" \
    --location "${LOCATION}" \
    --tags llaminar-purpose=amx-ci-spot \
    -o none

echo "==> Ensuring OIDC identity (${APP_NAME} Entra App, or ARM User-Assigned Managed Identity fallback)"
IDENTITY_KIND="entra-app"
APP_ID=""
SP_OBJECT_ID=""
if APP_ID="$(az ad app list --display-name "${APP_NAME}" --query '[0].appId' -o tsv 2>/dev/null)" && [[ -n "${APP_ID}" ]]; then
    APP_OBJECT_ID="$(az ad app show --id "${APP_ID}" --query id -o tsv)"
elif APP_ID="$(az ad app create --display-name "${APP_NAME}" --query appId -o tsv 2>/dev/null)" && [[ -n "${APP_ID}" ]]; then
    APP_OBJECT_ID="$(az ad app show --id "${APP_ID}" --query id -o tsv)"
else
    IDENTITY_KIND="uami"
    UAMI_NAME="id-${APP_NAME}"
    echo "  [info] Entra App registration unavailable; creating RG-scoped User-Assigned Managed Identity ${UAMI_NAME}"
    az identity create \
        --subscription "${SUBSCRIPTION_ID}" \
        --resource-group "${RESOURCE_GROUP}" \
        --name "${UAMI_NAME}" \
        --location "${LOCATION}" \
        --tags llaminar-purpose=amx-ci-spot \
        -o none
    APP_ID="$(az identity show --subscription "${SUBSCRIPTION_ID}" -g "${RESOURCE_GROUP}" -n "${UAMI_NAME}" --query clientId -o tsv)"
    SP_OBJECT_ID="$(az identity show --subscription "${SUBSCRIPTION_ID}" -g "${RESOURCE_GROUP}" -n "${UAMI_NAME}" --query principalId -o tsv)"
fi

if [[ "${IDENTITY_KIND}" == "entra-app" ]]; then
    SP_OBJECT_ID="$(az ad sp list --filter "appId eq '${APP_ID}'" --query '[0].id' -o tsv)"
    if [[ -z "${SP_OBJECT_ID}" ]]; then
        SP_OBJECT_ID="$(az ad sp create --id "${APP_ID}" --query id -o tsv)"
    fi
fi

ensure_federated_cred() {
    local name="$1"
    local subject="$2"
    local desc="$3"
    if [[ "${IDENTITY_KIND}" == "uami" ]]; then
        az identity federated-credential create \
            --subscription "${SUBSCRIPTION_ID}" \
            --resource-group "${RESOURCE_GROUP}" \
            --identity-name "id-${APP_NAME}" \
            --name "${name}" \
            --issuer "https://token.actions.githubusercontent.com" \
            --subject "${subject}" \
            --audiences "api://AzureADTokenExchange" \
            -o none
        echo "  [ok] UAMI federated credential ${name} -> ${subject}"
        return 0
    fi
    if az ad app federated-credential show --id "${APP_OBJECT_ID}" --federated-credential-id "${name}" >/dev/null 2>&1; then
        echo "  [ok] federated credential ${name} already exists"
        return 0
    fi
    az ad app federated-credential create \
        --id "${APP_OBJECT_ID}" \
        --parameters "$(cat <<JSON
{
  "name": "${name}",
  "issuer": "https://token.actions.githubusercontent.com",
  "subject": "${subject}",
  "description": "${desc}",
  "audiences": ["api://AzureADTokenExchange"]
}
JSON
)" -o none
    echo "  [created] federated credential ${name} -> ${subject}"
}

echo "==> Configuring GitHub Actions OIDC federated identity credentials (zero static client secrets)"
ensure_federated_cred "github-pr" "repo:${REPOSITORY}:pull_request" "Llaminar AMX Spot CI pull_request runs"
ensure_federated_cred "github-master" "repo:${REPOSITORY}:ref:refs/heads/master" "Llaminar AMX Spot CI master runs"
ensure_federated_cred "github-env-amx" "repo:${REPOSITORY}:environment:azure-amx-spot" "Llaminar AMX Spot CI environment runs"

SCOPE="/subscriptions/${SUBSCRIPTION_ID}/resourceGroups/${RESOURCE_GROUP}"
echo "==> Assigning least-privilege Contributor role strictly on ${SCOPE}"
az role assignment create \
    --assignee-object-id "${SP_OBJECT_ID}" \
    --assignee-principal-type ServicePrincipal \
    --role Contributor \
    --scope "${SCOPE}" \
    -o none

echo ""
echo "=== Provisioning complete ==="
echo "GitHub Actions repository variables to configure on ${REPOSITORY}:"
echo "  AZURE_AMX_CLIENT_ID=${APP_ID}"
echo "  AZURE_AMX_TENANT_ID=${TENANT_ID}"
echo "  AZURE_AMX_SUBSCRIPTION_ID=${SUBSCRIPTION_ID}"
echo "  AZURE_AMX_RESOURCE_GROUP=${RESOURCE_GROUP}"
echo "  AZURE_AMX_LOCATION=${LOCATION}"
echo "  AZURE_AMX_VM_SIZE=Standard_E2ds_v6"

if [[ "${CONFIGURE_GITHUB}" == "true" ]]; then
    echo "==> Setting GitHub Actions variables on ${REPOSITORY}"
    gh variable set AZURE_AMX_CLIENT_ID --repo "${REPOSITORY}" --body "${APP_ID}"
    gh variable set AZURE_AMX_TENANT_ID --repo "${REPOSITORY}" --body "${TENANT_ID}"
    gh variable set AZURE_AMX_SUBSCRIPTION_ID --repo "${REPOSITORY}" --body "${SUBSCRIPTION_ID}"
    gh variable set AZURE_AMX_RESOURCE_GROUP --repo "${REPOSITORY}" --body "${RESOURCE_GROUP}"
    gh variable set AZURE_AMX_LOCATION --repo "${REPOSITORY}" --body "${LOCATION}"
    gh variable set AZURE_AMX_VM_SIZE --repo "${REPOSITORY}" --body "Standard_E2ds_v6"
    echo "==> GitHub Actions variables updated."
fi
