using System.Text.Json;
using System.Text.RegularExpressions;

namespace DuoObserver;

// The observer has no in-game models or save fields. These are data-only records.
internal sealed record Permission(string Code, long Until, bool PrivatePair)
{
    internal static Permission? Read()
    {
        if (!File.Exists(ModInfo.Config)) return null;
        var permission = JsonSerializer.Deserialize<Permission>(File.ReadAllText(ModInfo.Config));
        var now = DateTimeOffset.UtcNow.ToUnixTimeSeconds();
        return permission is { PrivatePair: true } && Regex.IsMatch(permission.Code, @"\A[0-9a-f]{32}\z")
            && permission.Until > now && permission.Until <= now + 14400 ? permission : null;
    }
}

internal sealed record PublicCheckpoint(int Act, int Floor, string Room, string Phase, int Round,
    int[][] Team, int[][] Enemies);

internal sealed record Receipt(int Seq, long ElapsedMs, string Phase, int Owner, string Action,
    string? Card, PublicCheckpoint State);

internal sealed record Header(string Schema, string Version, string Game, string Code, string Role,
    int Seat, string Mode, int Ascension, string[] Seats, string Platform);
