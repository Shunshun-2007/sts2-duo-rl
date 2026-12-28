using System.Diagnostics;
using System.Text;
using System.Text.Json;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Multiplayer.Game;
using MegaCrit.Sts2.Core.Runs;

namespace DuoObserver;

internal sealed class Observer
{
    private readonly Permission _permit;
    private readonly RunManager _rm;
    private readonly RunState _state;
    private readonly int _local;
    private readonly StreamWriter _writer;
    private readonly Stopwatch _clock = Stopwatch.StartNew();
    private int _seq;
    private bool _closed;

    internal Observer(Permission permit, RunManager rm, RunState state, int seat)
    {
        _permit = permit;
        _rm = rm;
        _state = state;
        _local = seat;
        string role = rm.NetService.Type.ToString();
        var header = new Header("duo-observer/1", ModInfo.Version, ModInfo.GameSha, permit.Code, role,
            seat, state.GameMode.ToString(), state.AscensionLevel, new [] {"SILENT","SILENT"},
            rm.NetService.Platform.ToString());
        Directory.CreateDirectory(ModInfo.Root);
        string path = Path.Combine(ModInfo.Root, $"{permit.Code}-{role}.jsonl");
        _writer = new StreamWriter(new FileStream(path, FileMode.CreateNew, FileAccess.Write,
            FileShare.Read), new UTF8Encoding(false)) { AutoFlush = true };
        try { _writer.WriteLine(JsonSerializer.Serialize(header)); }
        catch { _writer.Dispose(); throw; }
    }

    internal void Attach()
    {
        _rm.ActionQueueSet.ActionEnqueued += Enqueued;
        _rm.ActionExecutor.BeforeActionExecuted += Began;
        _rm.ActionExecutor.JustBeforeActionFinishedExecuting += Applied;
        _rm.MapSelectionSynchronizer.PlayerVoteChanged += Vote;
        _rm.PlayerChoiceSynchronizer.PlayerChoiceReceived += Choice;
        _rm.ActEntered += Act;
        _rm.RoomEntered += Room;
        Observe("open");
    }

    private PublicCheckpoint Snapshot()
    {
        var cm = CombatManager.Instance;
        var combat = cm.IsInProgress ? _state.Players[0].Creature.CombatState : null;
        var team = _state.Players.Select(p => new[] {p.Creature.CurrentHp, p.Creature.MaxHp,
            p.Creature.Block, p.PlayerCombatState?.Energy ?? 0,
            combat != null && cm.IsPlayerReadyToEndTurn(p) ? 1 : 0}).ToArray();
        var enemies = combat?.Enemies.Where(e => e.IsAlive).Select(e =>
            new[] {e.CurrentHp, e.MaxHp, e.Block}).ToArray() ?? Array.Empty<int[]>();
        return new PublicCheckpoint(_state.CurrentActIndex + 1, _state.TotalFloor,
            _state.CurrentRoom?.RoomType.ToString() ?? "None", _rm.ActionQueueSynchronizer.CombatState.ToString(),
            combat?.RoundNumber ?? 0, team, enemies);
    }

    private void Enqueued(GameAction action) => Observe("queue", action);
    private void Began(GameAction action) => Observe("begin", action);
    private void Applied(GameAction action) => Observe("applied", action);
    internal void Request(GameAction action) => Observe("request", action);
    private void Act() => Observe("act");
    private void Room() => Observe("room");
    private void Vote(Player player, MapVote? from, MapVote? to) => Observe("vote", player:player);
    private void Choice(Player player, uint id, NetPlayerChoiceResult ignored) => Observe("choice", player:player);

    private void Observe(string phase, GameAction? action = null, Player? player = null)
    {
        try
        {
            if (_closed) return;
            if (_permit != Permission.Read() || _seq >= 100000)
            {
                ModEntry.Close(false);
                return;
            }
            int owner = -1;
            string kind = "None";
            string? card = null;
            if (action != null)
            {
                // No inspection of serialized action contents, candidate arrays or pending choices.
                if (action is not (PlayCardAction or EndPlayerTurnAction or UsePotionAction)) return;
                owner = _state.GetPlayerSlotIndex(action.OwnerId);
                if (owner is not (0 or 1) || (phase == "request" && owner != _local)) return;
                kind = action.GetType().Name;
                if (phase == "applied" && action is PlayCardAction play)
                    card = play.CardModelId.Entry;
            }
            if (player != null)
            {
                owner = _state.GetPlayerSlotIndex(player);
                if (owner != _local) return;
            }
            var row = new Receipt(_seq++, _clock.ElapsedMilliseconds, phase, owner, kind, card, Snapshot());
            _writer.WriteLine(JsonSerializer.Serialize(row));
        }
        catch (Exception) { ModEntry.Close(false); }
    }

    internal void Stop(bool complete)
    {
        if (_closed) return;
        try
        {
            if (complete) Observe("close");
        }
        finally
        {
            _closed = true;
            try
            {
                _rm.ActionQueueSet.ActionEnqueued -= Enqueued;
                _rm.ActionExecutor.BeforeActionExecuted -= Began;
                _rm.ActionExecutor.JustBeforeActionFinishedExecuting -= Applied;
                _rm.MapSelectionSynchronizer.PlayerVoteChanged -= Vote;
                _rm.PlayerChoiceSynchronizer.PlayerChoiceReceived -= Choice;
                _rm.ActEntered -= Act;
                _rm.RoomEntered -= Room;
            }
            finally { _writer.Dispose(); }
        }
    }
}
