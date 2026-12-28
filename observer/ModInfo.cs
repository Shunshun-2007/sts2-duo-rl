namespace DuoObserver;

internal static class ModInfo
{
    internal const string Id = "DuoObserver";
    internal const string Version = "0.1.0";
    internal const string GameSha = "395dc11003ea6abed934d9ce13cec62c151715b30399a0d7805978a4e3bdbbf0";
    internal static string Root => Path.Combine(Environment.GetFolderPath(
        Environment.SpecialFolder.LocalApplicationData), "Sts2DuoRL", "observer");
    internal static string Config => Path.Combine(Root, "allow.json");
}
