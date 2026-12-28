using System.Security.Cryptography;
using HarmonyLib;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Modding;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Platform;
using MegaCrit.Sts2.Core.Runs;

namespace DuoObserver;

[ModInitializer(nameof(Initialize))]
public static class ModEntry
{
    private static Observer? _current;
    private static Permission? _permission;
    private static bool _loaded;

    public static void Initialize()
    {
        try
        {
            if (_loaded || Permission.Read() is not { } permission) return;
            string file = typeof(RunManager).Assembly.Location;
            if (string.IsNullOrWhiteSpace(file)) return;
            using var stream = File.OpenRead(file);
            if (!string.Equals(Convert.ToHexString(SHA256.HashData(stream)), ModInfo.GameSha,
                    StringComparison.OrdinalIgnoreCase)) return;
            // Only two observation hooks. No prefix returns a value or modifies an argument.
            new Harmony("org.sts2duo.observer").PatchAll(typeof(ModEntry).Assembly);
            RunManager.Instance.RunStarted += OnStarted;
            _permission = permission;
            _loaded = true;
        }
        catch (Exception) { Close(false); }
    }

    private static void OnStarted(RunState state)
    {
        try
        {
            Close(false);
            var permit = Permission.Read();
            var rm = RunManager.Instance;
            if (permit is null || permit != _permission || state.Players.Count != 2 ||
                state.IsCustomGame || state.AscensionLevel != 10 ||
                state.GameMode is not (GameMode.Standard or GameMode.Dread) ||
                rm.NetService.Type is not (NetGameType.Host or NetGameType.Client) ||
                rm.NetService.Platform != PlatformType.Steam ||
                state.Players.Any(p => p.Character.Id.Entry != "SILENT")) return;
            int seat = state.GetPlayerSlotIndex(rm.NetService.NetId);
            if (seat is not (0 or 1)) return;
            _permission = null;  // A code can arm at most one matching run.
            var obs = new Observer(permit, rm, state, seat);
            _current = obs;
            obs.Attach();
        }
        catch (Exception) { Close(false); }
    }

    internal static void Close(bool complete)
    {
        try
        {
            var old = _current;
            _current = null;
            old?.Stop(complete);
        }
        catch (Exception) { /* Incomplete files are rejected by the verifier. */ }
    }

    [HarmonyPatch(typeof(ActionQueueSynchronizer), nameof(ActionQueueSynchronizer.RequestEnqueue),
        new Type[] { typeof(GameAction) })]
    private static class RequestTap
    {
        private static void Prefix(ActionQueueSynchronizer __instance, GameAction __0)
        {
            try
            {
                if (_current != null && ReferenceEquals(__instance, RunManager.Instance.ActionQueueSynchronizer))
                    _current.Request(__0);
            }
            catch (Exception) { Close(false); }
        }
    }

    [HarmonyPatch(typeof(RunManager), nameof(RunManager.CleanUp), new Type[] { typeof(bool) })]
    private static class EndTap
    {
        private static void Prefix(RunManager __instance)
        {
            try
            {
                if (ReferenceEquals(__instance, RunManager.Instance)) Close(true);
            }
            catch (Exception) { Close(false); }
        }
    }
}
