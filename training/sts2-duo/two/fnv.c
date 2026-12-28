/* Same unsigned FNV-1a as spire.proto.fnv1a32 for the transport table checks.
   No dependency on the C runtime. A valid empty table has hash 2166136261. */
#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
EXPORT unsigned int duo_transport_fnv(const unsigned char *s, unsigned int n) {
    unsigned int h = 2166136261u;
    for (unsigned int i = 0; i < n; ++i)
        h = (h ^ s[i]) * 16777619u;
    return h;
}
