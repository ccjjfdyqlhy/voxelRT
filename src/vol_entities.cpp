#include "vol_entities.h"
#include <cstring>

const char* volEntityKindName(int kind) {
    switch (kind) {
        case VOLK_CLOUD:      return "cloud";
        case VOLK_FOG:        return "fog";
        case VOLK_LIGHT:      return "light";
        case VOLK_ATMOSPHERE: return "atmosphere";
        default:              return "?";
    }
}

int volEntityKindFromName(const char* name) {
    if (!name) return -1;
    if (!strcmp(name, "cloud") || !strcmp(name, "cumulus") ||
        !strcmp(name, "clouds") || !strcmp(name, "volume_cloud"))
        return VOLK_CLOUD;
    if (!strcmp(name, "fog") || !strcmp(name, "volumetric_fog") ||
        !strcmp(name, "mist") || !strcmp(name, "haze"))
        return VOLK_FOG;
    if (!strcmp(name, "light") || !strcmp(name, "volumetric_light") ||
        !strcmp(name, "godray") || !strcmp(name, "god_ray") ||
        !strcmp(name, "shaft") || !strcmp(name, "lightshaft"))
        return VOLK_LIGHT;
    if (!strcmp(name, "atmosphere") || !strcmp(name, "atmo") ||
        !strcmp(name, "scatter"))
        return VOLK_ATMOSPHERE;
    return -1;
}

const char* volCloudTypeName(int type) {
    switch (type) {
        case VC_CUMULUS: return "cumulus";
        case VC_CIRRUS:  return "cirrus";
        case VC_STORM:   return "storm";
        default:         return "?";
    }
}

int volCloudTypeFromName(const char* name) {
    if (!name) return -1;
    if (!strcmp(name, "cumulus") || !strcmp(name, "cumulus_cloud") ||
        !strcmp(name, "cumulo"))
        return VC_CUMULUS;
    if (!strcmp(name, "cirrus") || !strcmp(name, "cirrocumulus") ||
        !strcmp(name, "wisp"))
        return VC_CIRRUS;
    if (!strcmp(name, "storm") || !strcmp(name, "cumulonimbus") ||
        !strcmp(name, "anvil"))
        return VC_STORM;
    return -1;
}
